"""Operator confirmation only; never derive metadata from historical accuracy."""
import argparse
from backend.app.model_registry import get_model,artifact_path,model_status
from ml.registry_tools import artifact_digest,save_override

def main():
    p=argparse.ArgumentParser()
    p.add_argument("model_id",choices=["dcnn","alexnet","densenet201","mobilenetv2","vgg16","resnet101"])
    p.add_argument("--input-size",type=int,required=True)
    p.add_argument("--preprocessing",choices=["raw_0_255","unit_0_1","minus1_1"],required=True)
    p.add_argument("--output",choices=["softmax","sigmoid","logits","logit"],required=True)
    p.add_argument("--class-order",choices=["benign,malignant","malignant,benign"],required=True)
    p.add_argument("--evidence",required=True,help="Original training config/documentation reference; do not guess.")
    p.add_argument("--confirm",action="store_true",required=True)
    a=p.parse_args()
    m=get_model(a.model_id);path=artifact_path(m)
    status=model_status(m,True)
    if status in ("missing","lfs_pointer","checksum_mismatch","size_mismatch"):raise SystemExit("Artifact not valid: "+status)
    if not 16<=a.input_size<=1024:raise SystemExit("Unsupported input dimension.")
    digest=artifact_digest(path)
    m.update(input_size=[a.input_size,a.input_size],preprocessing=a.preprocessing,output=a.output,classes=a.class_order.split(","),verified=True,notes="Operator-confirmed metadata: "+a.evidence,sha256=digest,size_bytes=path.stat().st_size)
    # Sanity test with a synthetic tensor, not a research result.
    import tensorflow as tf
    import numpy as np
    from ml.inference import scores_from_output,preprocess
    from PIL import Image
    model=tf.keras.models.load_model(path,compile=False,safe_mode=True)
    if len(model.inputs)!=1 or tuple(model.input_shape[1:])!=(a.input_size,a.input_size,3):raise SystemExit("Model input shape mismatch.")
    scores_from_output(model(preprocess(Image.new("RGB",(a.input_size,a.input_size)),m),training=False).numpy(),a.output)
    save_override(m)
    print("Registry enabled by operator metadata confirmation. Synthetic shape check passed. Clinical validity not established.")
if __name__=="__main__":main()
