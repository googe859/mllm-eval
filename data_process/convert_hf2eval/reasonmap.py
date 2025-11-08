import datasets
from tqdm import tqdm
import json
reasonmap_hf = datasets.load_dataset('/mnt/bn/ic-vlm/personal/duyifan/data/ReasonMap/')
import ipdb
ipdb.set_trace()
print(reasonmap_hf)
reasonmap = []
prompt = "<image>"
for i, data in enumerate(tqdm(reasonmap_hf)):
    question = data['question']
    answer = data['answer']
    instruction = f"{prompt} {question}"
    images = []
    pil_image = data['image'].convert("RGB")
    width, height = pil_image.size
    if width < 28:
        pil_image = pil_image.resize((28, height))
        print(i)
        
    if height < 28:
        pil_image = pil_image.resize((width, 28))
        print(data['question_id'])
        
    pil_image.save(f'/mnt/bn/ic-vlm/personal/duyifan/data/reasonmap_game_images/image_{i}.jpg')
    images.append(f'/mnt/bn/ic-vlm/personal/duyifan/data/reasonmap_game_images/image_{i}.jpg')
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
        "id": i,
        "messages": messages,
        "images": images,
        "catagory": data['catagory']
    }
    reasonmap.append(new_dict)
with open("data/reasonmap_game.json", "w") as f:
    json.dump(reasonmap, f, indent=4)