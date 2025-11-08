import datasets
from tqdm import tqdm
import json
videommmu_ada = datasets.load_dataset('lmms-lab/VideoMMMU', "Adaptation")['test']
videommmu_com = datasets.load_dataset('lmms-lab/VideoMMMU', "Comprehension")['test']
videommmu_per = datasets.load_dataset('lmms-lab/VideoMMMU', "Perception")['test']

videommmu = []
for data in tqdm(videommmu_ada):
    data_id = data['id']
    question = data['question']
    answer = data['answer']
    if data["question_type"] == "open":
        instruction = f"<video>You should watch and learn the video content. Then apply what you learned to answer the following question.\nQuestion: {question}\nPlease think step by step and give your final answer at the end in the format 'Answer: '."
    elif data["question_type"] == "multiple-choice" or data['question_type'] == "None":
        text_options = "\n".join([f"{chr(65 + i)}. {option}" for i, option in enumerate(data['options'])])
        instruction = f"<video>You should watch and learn the video content. Then apply what you learned to answer the following multi-choice question.\nQuestion: {question}\nChoices: {text_options}\nPlease think step by step and give your final answer at the end in the format 'Answer: '."
    instruction = instruction.replace("<image 1>", "<image 1><image>")
    images = []
    pil_image = data['image'].convert("RGB")
    width, height = pil_image.size
    if width < 28:
        pil_image = pil_image.resize((28, height))
        print(data['id'])
        pil_image.save(f'/mnt/bn/ic-vlm/personal/duyifan/data/VideoMMMU/images/{data["id"]}_image.jpg')
    if height < 28:
        pil_image = pil_image.resize((width, 28))
        print(data['id'])
        pil_image.save(f'/mnt/bn/ic-vlm/personal/duyifan/data/VideoMMMU/images/{data["id"]}_image.jpg')
    pil_image.save(f'/mnt/bn/ic-vlm/personal/duyifan/data/VideoMMMU/images/{data["id"]}_image.jpg')
    images.append(f'/mnt/bn/ic-vlm/personal/duyifan/data/VideoMMMU/images/{data["id"]}_image.jpg')
    videos = ["/mnt/bn/ic-vlm/personal/duyifan/data/VideoMMMU/videos/" + data['id'] + ".mp4"]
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
        "videos": videos,
        "images": images,
        "question": question,
        "options": data['options'],
        "answer": answer,
        "question_type": data["question_type"]
    }
    videommmu.append(new_dict)

for data in tqdm(videommmu_com):
    data_id = data['id']
    question = data['question']
    answer = data['answer']
    if data["question_type"] == "open":
        instruction = f"<video>Please ignore the Quiz question in last frame of the video.\n{question}\nPlease think step by step and give your final answer at the end in the format 'Answer: '."
    elif data["question_type"] == "multiple-choice" or data['question_type'] == "None":
        text_options = "\n".join([f"{chr(65 + i)}. {option}" for i, option in enumerate(data['options'])])
        instruction = f"<video>Please ignore the Quiz question in last frame of the video.\n{question}\nChoices: {text_options}\nPlease think step by step and give your final answer at the end in the format 'Answer: '."
    instruction = instruction.replace("<image 1>", "<image 1><image>")
    videos = ["/mnt/bn/ic-vlm/personal/duyifan/data/VideoMMMU/videos/" + data['id'] + ".mp4"]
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
        "videos": videos,
        "question": question,
        "options": data['options'],
        "answer": answer,
        "question_type": data["question_type"]
    }
    videommmu.append(new_dict)

for data in tqdm(videommmu_per):
    data_id = data['id']
    question = data['question']
    answer = data['answer']
    if data["question_type"] == "open":
        instruction = f"<video>Please ignore the Quiz question in last frame of the video.\n{question}\nPlease think step by step and give your final answer at the end in the format 'Answer: '."
    elif data["question_type"] == "multiple-choice" or data['question_type'] == "None":
        text_options = "\n".join([f"{chr(65 + i)}. {option}" for i, option in enumerate(data['options'])])
        instruction = f"<video>Please ignore the Quiz question in last frame of the video.\n{question}\nChoices: {text_options}\nPlease think step by step and give your final answer at the end in the format 'Answer: '."
    instruction = instruction.replace("<image 1>", "<image 1><image>")
    videos = ["/mnt/bn/ic-vlm/personal/duyifan/data/VideoMMMU/videos/" + data['id'] + ".mp4"]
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
        "videos": videos,
        "question": question,
        "options": data['options'],
        "answer": answer,
        "question_type": data["question_type"]
    }
    videommmu.append(new_dict)

with open("data/videommmu.json", "w") as f:
    json.dump(videommmu, f, indent=4)