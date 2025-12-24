import os
import cv2
import time
import random
import base64
import common
import logging
from io import BytesIO
from PIL import Image
from mimetypes import guess_type
import openai
from dotenv import load_dotenv

load_dotenv()
# yunwu API configuration
api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_BASE_URL")
model_name = os.getenv("OPENAI_MODEL_NAME","gpt-5-chat-latest")

client = openai.OpenAI( # Changed to standard OpenAI client
    api_key=api_key,
    base_url=base_url,
    max_retries=0, 
)

def answer_wrapper(messages, max_tks=2048, temperature=0.0, structured=False, tools=None):
    model_name = os.getenv("OPENAI_MODEL_NAME","gpt-5-chat-latest")   
    answer = None
    max_trials = 3 # Define how many times to retry in case of specific errors
    
    # 如果请求结构化输出但失败，尝试非结构化输出
    if structured:
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tks,
                response_format={"type": "json_object"},
            )
            answer = response.choices[0].message.content
        except Exception as e:
            if "Json mode is not supported" in str(e):
                # 如果 JSON 模式不支持，尝试非结构化输出
                try:
                    response = client.chat.completions.create(
                        model=model_name,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tks,
                    )
                    answer = response.choices[0].message.content
                except Exception as e2:
                    logging.error(f"Failed to get non-structured response: {e2}")
                    return None
            else:
                logging.error(f"API error: {e}")
                return None
    else:
        # 原有的非结构化输出逻辑
        for attempt in range(max_trials):
            try:
                response = client.chat.completions.create(
                    model=model_name,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tks,
                )
                answer = response.choices[0].message.content
                break
            except Exception as e:
                if attempt == max_trials - 1:
                    logging.error(f"Failed after {max_trials} attempts: {e}")
                    return None
                time.sleep(2 * (attempt + 1))
    
    return answer

def input_image_to_data_url(image_rgb_array, image_format="PNG") :
    # Convert numpy array to PIL Image
    image = Image.fromarray(image_rgb_array)
    # Convert the image to a bytes object
    buffered = BytesIO()
    image.save(buffered, format=image_format)
    # Guess the MIME type from the image format
    mime_type, _ = guess_type(f"dummy.{image_format.lower()}")
    if mime_type is None:
        mime_type = "application/octet-stream"  # Default MIME type if none is found
    # Encode the image to base64
    base64_encoded_data = base64.b64encode(buffered.getvalue()).decode("utf-8")
    # Construct the data URL
    return f"data:{mime_type};base64,{base64_encoded_data}"

def local_image_to_data_url(image_path):
    api_image_size_limit = 20 * 1024 * 1024# 20M
    if os.path.getsize(image_path) >= api_image_size_limit:
        img = cv2.imread(image_path)
        h, w, _ = img.shape
        resized_img = cv2.resize(img, (w//2, h//2))
        resized_img_rgb = cv2.cvtColor(resized_img, cv2.COLOR_BGR2RGB)
        return input_image_to_data_url(resized_img_rgb)

    # Guess the MIME type of the image based on the file extension
    mime_type, _ = guess_type(image_path)
    if mime_type is None:
        mime_type = "application/octet-stream"  # Default MIME type if none is found
    # Read and encode the image file
    with open(image_path, "rb") as image_file:
        base64_encoded_data = base64.b64encode(image_file.read()).decode("utf-8")
    # Construct the data URL
    return f"data:{mime_type};base64,{base64_encoded_data}"
