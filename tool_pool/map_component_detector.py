import os
os.sys.path.append(f"{os.path.dirname(os.path.realpath(__file__))}/..")
from dependencies.ultralytics import YOLOv10

class map_component_detector:
    def __init__(self, model_path="./dependencies/models/det_component/weights/best.pt"):
        self.model = YOLOv10(model_path)

    def detect(self, image_path):
        objs = self.model.predict(source=image_path)[0]
        return objs

if __name__ == "__main__":
    map_component_detector = map_component_detector()
    print(map_component_detector.detect("D:\项目数据\毕业流程\小论文\GraphRAG\JPG\沟里地质矿产.JPG"))
