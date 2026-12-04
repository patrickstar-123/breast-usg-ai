"""Export trained .keras classifier and U-Net segmenter models to ONNX for fast CPU inference."""
import argparse
import os
import shutil

import numpy as np

from src.calibration import CALIBRATION_FILENAME
from src.image_utils import IMG_SIZE
from src.model_io import load_keras_model, record_model_checksum

DEFAULT_MODELS_DIR = "saved_models"
DEFAULT_OUT_DIR = "onnx_models"


def _apply_numpy2_tf2onnx_compat():
    """Patch np.cast removed in NumPy 2.0 so tf2onnx imports cleanly on NumPy 2.x."""
    if not hasattr(np, "cast"):
        np.cast = {
            t: (lambda x, dt=t: np.asarray(x, dtype=dt))
            for t in (np.float32, np.float64, np.int32, np.int64, np.uint8, np.bool_)
        }


def _extract_gradcam_head_weights(classifier, target_layer_idx=None):
    """Extract (w1, b1, w2) from the 2-layer Dense head after pooling."""
    import tensorflow as tf

    if len(classifier.inputs) == 2:
        w1, b1 = classifier.get_layer("head_dense_1").get_weights()
        w2, _ = classifier.get_layer("head_probs").get_weights()
        return {
            "w1": np.asarray(w1, dtype=np.float32),
            "b1": np.asarray(b1, dtype=np.float32),
            "w2": np.asarray(w2, dtype=np.float32),
        }

    if target_layer_idx is None:
        return None
    dense_layers = [
        layer
        for layer in classifier.layers[target_layer_idx + 1 :]
        if isinstance(layer, tf.keras.layers.Dense)
    ]
    if len(dense_layers) < 2:
        return None
    w1, b1 = dense_layers[0].get_weights()
    w2, _ = dense_layers[1].get_weights()
    return {
        "w1": np.asarray(w1, dtype=np.float32),
        "b1": np.asarray(b1, dtype=np.float32),
        "w2": np.asarray(w2, dtype=np.float32),
    }


def export_models(models_dir=DEFAULT_MODELS_DIR, out_dir=DEFAULT_OUT_DIR, opset=17):
    """Convert .keras classifier & segmenter into ONNX files + checksums + Grad-CAM weights."""
    import tensorflow as tf

    _apply_numpy2_tf2onnx_compat()
    try:
        import tf2onnx
    except ImportError as exc:
        raise ImportError(
            "tf2onnx is required to export ONNX models. Install it with: pip install tf2onnx onnx"
        ) from exc

    cls_in = os.path.join(models_dir, "busi_classifier.keras")
    seg_in = os.path.join(models_dir, "busi_segmenter.keras")
    classifier = load_keras_model(cls_in)
    segmenter = load_keras_model(seg_in)

    os.makedirs(out_dir, exist_ok=True)
    cls_onnx_path = os.path.join(out_dir, "busi_classifier.onnx")
    seg_onnx_path = os.path.join(out_dir, "busi_segmenter.onnx")

    if len(classifier.inputs) == 2:
        cls_input_spec = (
            tf.TensorSpec([None, IMG_SIZE, IMG_SIZE, 3], tf.float32, name="image_input"),
            tf.TensorSpec([None, IMG_SIZE, IMG_SIZE, 1], tf.float32, name="mask_input"),
        )
        backbone_submodel = tf.keras.Model(
            classifier.inputs[0], classifier.get_layer("gradcam_target").output
        )

        @tf.function(input_signature=cls_input_spec)
        def cls_fn(image_x, mask_x):
            conv_out = backbone_submodel(image_x, training=False)
            m8 = classifier.get_layer("mask_downsample")(mask_x, training=False)
            masked_conv = classifier.get_layer("mask_guided_features")([conv_out, m8])
            gap_g = classifier.get_layer("gap_global")(conv_out)
            gap_l = classifier.get_layer("gap_lesion")(masked_conv)
            m_mean = classifier.get_layer("mask_area_stat")(m8)
            m_peak = classifier.get_layer("mask_peak_stat")(m8)
            fused = classifier.get_layer("fuse_features")([gap_g, gap_l, m_mean, m_peak])
            h = classifier.get_layer("head_dense_1")(fused)
            probs = classifier.get_layer("head_probs")(h)
            return {"probs": probs, "conv_out": conv_out}

        head_weights = _extract_gradcam_head_weights(classifier)
        if head_weights is not None:
            np.savez(os.path.join(out_dir, "gradcam_head.npz"), **head_weights)
    else:
        cls_input_spec = (tf.TensorSpec([None, IMG_SIZE, IMG_SIZE, 3], tf.float32, name="input"),)
        target_layer_idx = None
        for idx, layer in enumerate(classifier.layers):
            if isinstance(layer, tf.keras.Model):
                target_layer_idx = idx
                break

        if target_layer_idx is not None:
            @tf.function(input_signature=cls_input_spec)
            def cls_fn(x):
                h = x
                for layer in classifier.layers[:target_layer_idx]:
                    if isinstance(layer, tf.keras.layers.InputLayer):
                        continue
                    h = layer(h, training=False)
                conv_out = classifier.layers[target_layer_idx](h, training=False)
                y = conv_out
                for layer in classifier.layers[target_layer_idx + 1 :]:
                    y = layer(y, training=False)
                return {"probs": y, "conv_out": conv_out}

            head_weights = _extract_gradcam_head_weights(classifier, target_layer_idx)
            if head_weights is not None:
                np.savez(os.path.join(out_dir, "gradcam_head.npz"), **head_weights)
        else:
            @tf.function(input_signature=cls_input_spec)
            def cls_fn(x):
                return {"probs": classifier(x, training=False)}

    seg_input_spec = (tf.TensorSpec([None, IMG_SIZE, IMG_SIZE, 3], tf.float32, name="input"),)

    @tf.function(input_signature=seg_input_spec)
    def seg_fn(x):
        return {"mask_prob": segmenter(x, training=False)}

    tf2onnx.convert.from_function(
        cls_fn, input_signature=cls_input_spec, opset=opset, output_path=cls_onnx_path
    )
    tf2onnx.convert.from_function(
        seg_fn, input_signature=seg_input_spec, opset=opset, output_path=seg_onnx_path
    )

    cal_src = os.path.join(models_dir, CALIBRATION_FILENAME)
    if os.path.exists(cal_src):
        shutil.copy2(cal_src, os.path.join(out_dir, CALIBRATION_FILENAME))

    cls_sha = record_model_checksum(cls_onnx_path)
    seg_sha = record_model_checksum(seg_onnx_path)
    return {
        "classifier_onnx": cls_onnx_path,
        "segmenter_onnx": seg_onnx_path,
        "classifier_sha256": cls_sha,
        "segmenter_sha256": seg_sha,
    }


def main():
    parser = argparse.ArgumentParser(description="Export BUSI .keras models to ONNX.")
    parser.add_argument("--models-dir", default=DEFAULT_MODELS_DIR)
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    info = export_models(models_dir=args.models_dir, out_dir=args.out_dir, opset=args.opset)
    print(f"Exported classifier -> {info['classifier_onnx']} (sha256: {info['classifier_sha256'][:12]}...)")
    print(f"Exported segmenter  -> {info['segmenter_onnx']} (sha256: {info['segmenter_sha256'][:12]}...)")


if __name__ == "__main__":
    main()
