import datasets
from tqdm import tqdm
import json
mmvu_hf = datasets.load_dataset('/global_data/pretrain_intern/duyifan/dataset/MMVU')['validation']
import ipdb
ipdb.set_trace()
print(mmvu_hf)
mmvu = []
prompt = "<video>Answer directly with the option letter from the given choices."
for data in tqdm(mmvu_hf):
    data_id = data['id']
    question = data['question']
    answer = data['answer']
    instruction = f"{prompt}\nQuestion: {question}"
    # instruction = prompt
    images = []
    pil_image = data['image'].convert("RGB")
    width, height = pil_image.size
    if width < 28:
        pil_image = pil_image.resize((28, height))
        print(data['question_id'])
        pil_image.save(f'/data_train/mm_intern/duyifan/dataset/mmvu_images/{data["question_id"]}_image.jpg')
    if height < 28:
        pil_image = pil_image.resize((width, 28))
        print(data['question_id'])
        pil_image.save(f'/data_train/mm_intern/duyifan/dataset/mmvu_images/{data["question_id"]}_image.jpg')
    pil_image.save(f'/data_train/mm_intern/duyifan/dataset/mmvu_images/{data["question_id"]}_image.jpg')
    images.append(f'/data_train/mm_intern/duyifan/dataset/mmvu_images/{data["question_id"]}_image.jpg')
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
        "image_source": data['image_source'],
        "capability": data['capability'],
    }
    mmvu.append(new_dict)
with open("data/mmvu.json", "w") as f:
    json.dump(mmvu, f, indent=4)