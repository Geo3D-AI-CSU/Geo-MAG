import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import json
from enum import Enum
from deep_translator import GoogleTranslator
from transformers import AutoModel
from sentence_transformers import util

os.environ["TOKENIZERS_PARALLELISM"] = "false"

class geological_knwoledge_type(Enum):
    Component_Usage = 1
    Downstream_Task = 2
    Rock_Type = 3
    Rock_Age = 4
    Rock_Des = 5
    Mineralization_Related = 6 
    Structure = 7
    Stratigraphy = 8
    Magmatic = 9

class k2_knowledge_db:
    def __init__(self):
        self.embedding_model = AutoModel.from_pretrained("jinaai/jina-embeddings-v3", trust_remote_code=True)

        # load k2 expert knowledge base of rock type
        with open("./dependencies/knowledge/k2_rock_type.json", "r", encoding='utf-8') as f:
            rock_type_kb = json.load(f)
        self.rock_type_kb = {item["rock_value"]: item["rock_name"] for item in rock_type_kb}
        self.rock_type_embeddings = self.embedding_model.encode(list(self.rock_type_kb.keys()), task="text-matching")

        # load k2 expert knowledge base of rock age
        with open("./dependencies/knowledge/k2_rock_age.json", "r", encoding='utf-8') as f:
            rock_age_kb = json.load(f)
        self.rock_age_kb = {item["rock_value"]: item["rock_name"] for item in rock_age_kb}
        self.rock_age_embeddings = self.embedding_model.encode(list(self.rock_age_kb.keys()), task="text-matching")

        # load k2 expert knowledge base of rock detail
        with open("./dependencies/knowledge/k2_rock_detail.json", "r", encoding='utf-8') as f:
            rock_detail_kb = json.load(f)
        self.rock_detail_kb = {item["id"]: item["answer"] for item in rock_detail_kb}
        self.rock_detail_embeddings = self.embedding_model.encode(list(self.rock_detail_kb.keys()), task="text-matching")

        # load k2 expert knowledge base of component usage
        with open("./dependencies/knowledge/k2_usage.json", "r", encoding='utf-8') as f:
            component_usage_kb = json.load(f)
        self.component_usage_kb = {item["question"]: item["answer"] for item in component_usage_kb}
        self.component_usage_key_embeddings = self.embedding_model.encode(list(self.component_usage_kb.keys()), task="text-matching")

        # load k2 expert knowledge base of downstream task
        with open("./dependencies/knowledge/k2_expertise.json", "r", encoding='utf-8') as f:
            downstream_task_kb = json.load(f)
        self.downstream_task_kb = {item["question"]: item["answer"] for item in downstream_task_kb}
        self.downstream_task_key_embeddings = self.embedding_model.encode(list(self.downstream_task_kb.keys()), task="text-matching")

        # load k2 expert knowledge base of structure
        with open("./dependencies/knowledge/k2_structure.json", "r", encoding='utf-8') as f:
            structure_kb = json.load(f)
        self.structure_kb = {item["structure_value"]: item["structure_name"] for item in structure_kb}
        self.structure_embeddings = self.embedding_model.encode(list(self.structure_kb.keys()), task="text-matching")

        # load k2 expert knowledge base of stratigraphy
        with open("./dependencies/knowledge/k2_stratigraphy.json", "r", encoding='utf-8') as f:
            stratigraphy_kb = json.load(f)
        self.stratigraphy_kb = {item["stratigraphy_value"]: item["stratigraphy_name"] for item in stratigraphy_kb}
        self.stratigraphy_embeddings = self.embedding_model.encode(list(self.stratigraphy_kb.keys()), task="text-matching")

        # load k2 expert knowledge base of magmatic rocks
        with open("./dependencies/knowledge/k2_magmatic.json", "r", encoding='utf-8') as f:
            magmatic_kb = json.load(f)
        self.magmatic_kb = {item["magmatic_value"]: item["magmatic_name"] for item in magmatic_kb}
        self.magmatic_embeddings = self.embedding_model.encode(list(self.magmatic_kb.keys()), task="text-matching")

    def semantic_match(self, key_embeddings, d, target, threshold):
        keys = list(d.keys())
        target_embedding = self.embedding_model.encode(target, task="text-matching")
        similarities = util.cos_sim(target_embedding, key_embeddings)[0]
        matched_keys = [keys[i] for i in range(len(keys)) if similarities[i] >= threshold]
        return {key: d[key] for key in matched_keys}

    def get_rock_type(self, query):
        query = GoogleTranslator(source="auto", target="en").translate(query)
        rock_type = self.semantic_match(self.rock_type_embeddings, self.rock_type_kb, query, threshold=0.85)
        return rock_type

    def get_rock_age(self, query):
        query = GoogleTranslator(source="auto", target="en").translate(query)
        rock_age = self.semantic_match(self.rock_age_embeddings, self.rock_age_kb, query, threshold=0.85)
        return rock_age

    def get_rock_knowledge(self, query):
        query = GoogleTranslator(source="auto", target="en").translate(query)
        rock_detail = self.semantic_match(self.rock_detail_embeddings, self.rock_detail_kb, query, threshold=0.85)
        return rock_detail

    def get_component_usage_knowledge(self, query):
        query = "What is the function of " + GoogleTranslator(source="auto", target="en").translate(query) + " in geologic maps?"
        component_usage_knowledge = self.semantic_match(self.component_usage_key_embeddings, self.component_usage_kb, query, threshold=0.85)
        return component_usage_knowledge

    def get_downstream_task_knowledge(self, query):
        query = "How do geologists conduct the task of " + GoogleTranslator(source="auto", target="en").translate(query) + "?"
        downstream_task_knowledge = self.semantic_match(self.downstream_task_key_embeddings, self.downstream_task_kb, query, threshold=0.85)
        return downstream_task_knowledge

    def get_structure_knowledge(self, query):
        query = GoogleTranslator(source="auto", target="en").translate(query)
        structure_knowledge = self.semantic_match(self.structure_embeddings, self.structure_kb, query, threshold=0.85)
        return structure_knowledge

    def get_stratigraphy_knowledge(self, query):
        query = GoogleTranslator(source="auto", target="en").translate(query)
        stratigraphy_knowledge = self.semantic_match(self.stratigraphy_embeddings, self.stratigraphy_kb, query, threshold=0.85)
        return stratigraphy_knowledge

    def get_magmatic_knowledge(self, query):
        query = GoogleTranslator(source="auto", target="en").translate(query)
        magmatic_knowledge = self.semantic_match(self.magmatic_embeddings, self.magmatic_kb, query, threshold=0.85)
        return magmatic_knowledge

    def get_knowledge(self, type, query):
        if type == geological_knwoledge_type.Rock_Type:
            return self.get_rock_type(query)
        elif type == geological_knwoledge_type.Rock_Age:
            return self.get_rock_age(query)
        elif type == geological_knwoledge_type.Rock_Des:
            return self.get_rock_knowledge(query)
        elif type == geological_knwoledge_type.Component_Usage:
            return self.get_component_usage_knowledge(query)
        elif type == geological_knwoledge_type.Downstream_Task:
            return self.get_downstream_task_knowledge(query)
        elif type == geological_knwoledge_type.Structure:
            return self.get_structure_knowledge(query)
        elif type == geological_knwoledge_type.Stratigraphy:
            return self.get_stratigraphy_knowledge(query)
        elif type == geological_knwoledge_type.Magmatic:
            return self.get_magmatic_knowledge(query)
        else:
            return {}

if __name__ == "__main__":
    k2_knowledge_db = k2_knowledge_db()
    print(k2_knowledge_db.get_knowledge(geological_knwoledge_type.Component_Usage, "图例"))
    print(k2_knowledge_db.get_knowledge(geological_knwoledge_type.Downstream_Task, "获取当前区域的邻接信息"))
    print(k2_knowledge_db.get_knowledge(geological_knwoledge_type.Rock_Type, "沉积岩"))