import os
os.sys.path.append(f"{os.path.dirname(os.path.realpath(__file__))}/..")
import cv2
import json
from Core.Utils import api, prompt, vision, common
from tool_pool import k2_knowledge_db, geological_knwoledge_type
from tool_pool import map_component_detector
from tool_pool import map_legend_detector
from tool_pool import rock_type_and_age_db

class geologist_agent:
    def __init__(self):
        self.map_component_detector = map_component_detector()
        self.map_legend_detector = map_legend_detector()
        self.k2_knowledge_db = k2_knowledge_db()
        self.rock_type_db = rock_type_and_age_db("type")
        self.rock_age_db = rock_type_and_age_db("age")
# 调用yolov10识别每一个地图组件位置的边界框
    def get_map_layout(self, map_image_path):
        components = self.map_component_detector.detect(map_image_path)
        map_layout = {"regions": components}
        return map_layout

# 获取图例的基础元数据
    def get_legend_metadata(self, legend_image_path, legend_bndbox):
        legend_image = cv2.imread(legend_image_path)
        # 返回图例的边界框
        legends = self.map_legend_detector.detect(legend_image_path)

        # calculate text bndbox in legend.
        legend_units = legends.values()

        # calculate color of each color bndbox.抽取每一个颜色块的名称
        self.extract_legend_color(legend_image, legend_units)

        # ocr of each text bndbox.LLM抽取每一个颜色块的对应文字
        self.extract_legend_text(legend_image, legend_units)

        # rectify color bndbox in legend.矫正坐标，目的是获取原图中图文的坐标位置
        for legend in legend_units:
            for name in ["color_bndbox", "text_bndbox"]:
                x0, y0, x1, y1 = legend[name]
                x0 += legend_bndbox[0]
                y0 += legend_bndbox[1]
                x1 += legend_bndbox[0]
                y1 += legend_bndbox[1]
                legend[name] = [x0, y0, x1, y1]

        legend_metadata = {"legend": legends}
        # 格式 {'color_bndbox': [7927, 3712, 8066, 3805], 'text_bndbox': [8113, 3711, 8326, 3802], 'color': [102, 229, 152], 'color_name': 'Medium Aquamarine', 'text': '灰绿色辉绿岩', 'area': 0}
        return legend_metadata

    def extract_legend_color(self, image, legends):
        for legend in legends:
            bndbox = legend.get("color_bndbox", list())
            if len(bndbox) == 0 or not common.is_valid_bndbox(*bndbox, image.shape[1], image.shape[0]):
                legend["color"] = [255, 255, 255]
                legend["color_name"] = "White"
                continue
            cropped_image = vision.crop_image(image, bndbox)
            color = vision.calc_image_rgb(cropped_image)
            legend["color"] = list(map(int, color))
            legend["color_name"] = vision.rgb_to_color_name(color)

    def extract_legend_text(self, image, legends):
        h, w, _ = image.shape
        for legend in legends:
            x0, y0, x1, y1 = legend["text_bndbox"]
            if not common.is_valid_bndbox(x0, y0, x1, y1, w, h):
                legend["text"] = "unknown"
                continue
            unit_image = image[y0:y1, x0:x1]
            unit_image_rgb = cv2.cvtColor(unit_image, cv2.COLOR_BGR2RGB)
            # text = vision.image_ocr(unit_image)
            instructions = list()
            # 将裁切的图像作为URL传入
            instructions.append({"type": "image_url", "image_url": {"url": api.input_image_to_data_url(unit_image_rgb)}})
            instructions.append({"type": "text", "text": "Only output the OCR result of the given image."})
            messages = [
                {"role": "system", "content": "You are an OCR expert."},
                {"role": "user", "content": instructions},
            ]
            text = api.answer_wrapper(messages, structured=False)
            if text is not None:
                text = text.split(":")[-1].split("：")[-1].strip().strip("-")
            legend["text"] = text

    # 这两个方法是自己写的，有待商榷
    """提取增强的图例元数据，包含更详细的地质信息"""
    def extract_enhanced_legend_metadata(self, legend_image_path, legend_bndbox):
        
        legend_image = cv2.imread(legend_image_path)
        legend_image_rgb = cv2.cvtColor(legend_image, cv2.COLOR_BGR2RGB)
        
        # 使用增强的图例分析指令
        enhanced_instruction = prompt.get_enhanced_legend_instruction()
        
        instructions = list()
        instructions.append({"type": "image_url", "image_url": {"url": api.input_image_to_data_url(legend_image_rgb)}})
        instructions.append({"type": "text", "text": enhanced_instruction})
        
        messages = [
            {"role": "system", "content": prompt.system_prompt},
            {"role": "user", "content": instructions},
        ]
        
        enhanced_legend_data = api.answer_wrapper(messages, structured=True)
        
        # 获取基础图例信息
        basic_legend_metadata = self.get_legend_metadata(legend_image_path, legend_bndbox)
        
        # 合并基础和增强信息
        if enhanced_legend_data:
            basic_legend_metadata["enhanced_analysis"] = enhanced_legend_data
            
        return basic_legend_metadata
    """分析主图中的构造要素和空间关系"""
    def analyze_main_map_structures(self, main_map_image_path):
        
        main_map_image = cv2.imread(main_map_image_path)
        main_map_image_rgb = cv2.cvtColor(main_map_image, cv2.COLOR_BGR2RGB)
        
        # 使用增强的主图分析指令
        enhanced_instruction = prompt.get_enhanced_main_map_instruction()
        
        instructions = list()
        instructions.append({"type": "image_url", "image_url": {"url": api.input_image_to_data_url(main_map_image_rgb)}})
        instructions.append({"type": "text", "text": enhanced_instruction})
        
        messages = [
            {"role": "system", "content": prompt.system_prompt},
            {"role": "user", "content": instructions},
        ]
        
        structural_analysis = api.answer_wrapper(messages, structured=True)
        
        return structural_analysis if structural_analysis else {}
    
    def get_knowledge(self, type, query):
        if type == geological_knwoledge_type.Rock_Type:
            rock_type = self.rock_type_db.get_rock_type_or_age(query)
            geological_knowledge = {"rock_type": rock_type}
        elif type == geological_knwoledge_type.Rock_Age:
            rock_age = self.rock_age_db.get_rock_type_or_age(query)
            geological_knowledge = {"rock_age": rock_age}
        elif type == geological_knwoledge_type.Component_Usage:
            component_usage_knowledge = self.k2_knowledge_db.get_component_usage_knowledge(query)
            geological_knowledge = {"component_usage_knowledge": component_usage_knowledge}
        elif type == geological_knwoledge_type.Downstream_Task:
            downstream_task_knowledge = self.k2_knowledge_db.get_downstream_task_knowledge(query)
            geological_knowledge = {"downstream_task_knowledge": downstream_task_knowledge}
        elif type == geological_knwoledge_type.Rock_Des:
            rock_knowledge = self.k2_knowledge_db.get_rock_knowledge(query)
            geological_knowledge = {"rock_knowledge": rock_knowledge}
        return geological_knowledge


if __name__ == "__main__":
    image_path =r"C:\Users\Administrator\Desktop\gouli_map\沟里成矿预测.JPG"
    geologist_agent = geologist_agent()
    map_layout = geologist_agent.get_map_layout(image_path)
    print(map_layout)

    legend_path = "legend.jpg"
    image = cv2.imread(image_path)
    legend_bndbox = map_layout["regions"]["legend"][0]
    common.create_folder_by_file_path(legend_path)
    vision.crop_and_save_image(image, legend_bndbox, legend_path)
    legend_metadata = geologist_agent.extract_enhanced_legend_metadata(legend_path, legend_bndbox)
    print(legend_metadata)

    #{'regions': {'title': [[4241, 54, 5740, 532]], 'main_map': [[2231, 542, 7767, 5152]], 'legend': [[7823, 571, 9301, 4965]], 'scale': [[4682, 5209, 5352, 5358]], 'index_map': [[2321, 295, 2776, 560]], 'cross_section': [[2765, 5515, 7295, 6954], [237, 5407, 1965, 6771]], 'stratigraphic_column': [[43, 661, 2120, 2503]], 'others': [[6221, 5160, 7752, 5393], [223, 3413, 1959, 4945], [2311, 5162, 4136, 5395], [8136, 6064, 9240, 6725]]}}
