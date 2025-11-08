from tqdm import trange
import json
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None  # 设置为 None 表示不限制图片大小
import base64
from io import BytesIO
import pandas as pd
gmai_hf = pd.read_csv("/data_train/code/pretrain/mm_intern/duyifan/dataset/GMAI-MMBench/GMAI_mm_bench_VAL.tsv", sep="\t")
print(gmai_hf)
gmai = []
# prompt = "<image>Please first conduct reasoning, and then answer the question and provide the correct option letter, e.g., A, B, C, D, at the end."
# cot_prompt2 = "<image>Answer the following multiple-choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of the options. Think step by step before answering."
# prompt = "<image>Please first think deeply about the question, and then put the final answer in \\boxed{}."
prompt = "<image>Please directly answer the question with the choices."
for i in trange(len(gmai_hf)):
    data = gmai_hf.iloc[i]
    data_id = int(data['index'])
    question = data['question']
    answer = data['answer']
    choices = "Choices:\n"
    if type(data['A'])==str:
        choices += f"A. {data['A']}\n"
    if type(data['B'])==str:
        choices += f"B. {data['B']}\n"
    if type(data['C'])==str:
        choices += f"C. {data['C']}\n"
    if type(data['D'])==str:
        choices += f"D. {data['D']}\n"
    if type(data['E'])==str:
        choices += f"E. {data['E']}\n"
    instruction = f"{prompt}\nQuestion: {question}\n{choices}"
    images = []
    # # 解码 Base64 字符串为字节数据
    # image_data = base64.b64decode(data['image'])
    # # 将字节数据转换为 PIL 图像对象
    # pil_image = Image.open(BytesIO(image_data)).convert("RGB")
    # width, height = pil_image.size
    # if width < 28:
    #     pil_image = pil_image.resize((28, height))
    #     print(data['index'])
    #     pil_image.save(f'/data_train/code/pretrain/mm_intern/duyifan/dataset/gmai_images/{data["index"]}_image.jpg')
    # if height < 28:
    #     pil_image = pil_image.resize((width, 28))
    #     print(data['index'])
    #     pil_image.save(f'/data_train/code/pretrain/mm_intern/duyifan/dataset/gmai_images/{data["index"]}_image.jpg')
    # pil_image.save(f'/data_train/code/pretrain/mm_intern/duyifan/dataset/gmai_images/{data["index"]}_image.jpg')
    images.append(f'/data_train/code/pretrain/mm_intern/duyifan/dataset/gmai_images/{data["index"]}_image.jpg')
    messages = [
        {
            "content": instruction,
            "role": "user"
        },
        {
            "content": answer,
            "role": "assistant"
        }
    ]
    new_dict = {
        "id": data_id,
        "messages": messages,
        "images": images,
        "category": data['category'],
        "clinical VQA task": data['clinical VQA task'],
        "department": data['department'],
        "perceptual granularity": data['perceptual granularity'],
        "modality": data['modality'],
        "original task": data['original task'],
    }
    gmai.append(new_dict)
with open("data/gmai_direct.json", "w") as f:
    json.dump(gmai, f, indent=4)