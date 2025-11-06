import urllib.request

# Download YOLOv3 weights
weights_url = "https://pjreddie.com/media/files/yolov3.weights"
cfg_url = "https://raw.githubusercontent.com/pjreddie/darknet/master/cfg/yolov3.cfg"
names_url = "https://raw.githubusercontent.com/pjreddie/darknet/master/data/coco.names"

urllib.request.urlretrieve(weights_url, "yolov3.weights")
urllib.request.urlretrieve(cfg_url, "yolov3.cfg")
urllib.request.urlretrieve(names_url, "coco.names")

print("YOLOv3 files downloaded successfully!")
