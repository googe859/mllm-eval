import datasets
from tqdm import tqdm
import json
from PIL import Image
medxpertqa_mm_hf = datasets.load_dataset('/global_data/pretrain_intern/duyifan/dataset/MedXpertQA', 'MM')['test']
medxpertqa_text_hf = datasets.load_dataset('/global_data/pretrain_intern/duyifan/dataset/MedXpertQA', 'Text')['test']
# import ipdb
# ipdb.set_trace()
print(medxpertqa_mm_hf)
medxpertqa_mm = []
medxpertqa_text = []
# prompt = "<image>Please first conduct reasoning, and then answer the question and provide the correct option letter, e.g., A, B, C, D, at the end."
# cot_prompt2 = "<image>Answer the following multiple-choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of the options. Think step by step before answering."

# prompt = "<image>"
# for data in tqdm(medxpertqa_mm_hf):
#     prompt = "Please first think deeply about the question, and then put the final answer in \\boxed{}."
#     data_id = data['id']
#     question = data['question']
#     answer = data['label']
#     # instruction = prompt
#     images = []
#     for image_path in data['images']:
#         prompt = "<image>" + prompt
#         pil_image = Image.open("/global_data/pretrain_intern/duyifan/dataset/MedXpertQA/images/"+image_path).convert("RGB")
#         width, height = pil_image.size
#         if width < 28 or height < 28:
#             print(data['id'])
#         # if width < 28:
#         #     pil_image = pil_image.resize((28, height))
#         # if height < 28:
#         #     pil_image = pil_image.resize((width, 28))
#         # pil_image.save(f'/data_train/mm_intern/duyifan/dataset/mmvet_images/{data["question_id"]}_image.jpg')
#         images.append(f'/global_data/pretrain_intern/duyifan/dataset/MedXpertQA/images/{image_path}')
#     instruction = f"{prompt}\nQuestion: {question}"
#     messages = [
#         {
#             "content": instruction,
#             "role": "user"
#         },
#         {
#             "content": answer,
#             "role": "assistant"
#         }
#     ]
#     new_dict = {
#         "id": data_id,
#         "messages": messages,
#         "images": images,
#         "medical_task": data['medical_task'],
#         "body_system": data['body_system'],
#         "question_type": data['question_type'],
#     }
#     medxpertqa_mm.append(new_dict)
# with open("data/medxpertqa_mm.json", "w") as f:
#     json.dump(medxpertqa_mm, f, indent=4)

for data in tqdm(medxpertqa_text_hf):
    data_id = data['id']
    question = data['question']
    answer = data['label']
    prompt = "Please first think deeply about the question, and then put the final answer in \\boxed{}."
    instruction = f"{prompt}\nQuestion: {question}"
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
        "medical_task": data['medical_task'],
        "body_system": data['body_system'],
        "question_type": data['question_type'],
    }
    medxpertqa_text.append(new_dict)
with open("data/medxpertqa_text.json", "w") as f:
    json.dump(medxpertqa_text, f, indent=4)
