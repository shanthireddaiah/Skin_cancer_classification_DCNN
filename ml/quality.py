import numpy as np
def describe(image):
    """Descriptive image properties only; no diagnostic quality claims."""
    arr=np.asarray(image,dtype=np.uint8)
    average=float(arr.mean())
    result={"width":image.width,"height":image.height,"mean_brightness_0_255":round(average,1)}
    try:
        import cv2
        gray=cv2.cvtColor(arr,cv2.COLOR_RGB2GRAY)
        result["laplacian_variance"]=round(float(cv2.Laplacian(gray,cv2.CV_64F).var()),2)
    except ImportError:result["laplacian_variance"]=None
    return result
