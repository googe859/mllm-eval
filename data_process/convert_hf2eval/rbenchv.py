import datasets
from tqdm import tqdm
import json
rbenchv_hf = datasets.load_dataset('/mnt/bn/ic-vlm/personal/duyifan/data/R-Bench-V/')['game']
# import ipdb
# ipdb.set_trace()
print(rbenchv_hf)
rbenchv = []
prompt = "<image>"
for i, data in enumerate(tqdm(rbenchv_hf)):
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
        
    pil_image.save(f'/mnt/bn/ic-vlm/personal/duyifan/data/rbenchv_game_images/image_{i}.jpg')
    images.append(f'/mnt/bn/ic-vlm/personal/duyifan/data/rbenchv_game_images/image_{i}.jpg')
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
    rbenchv.append(new_dict)
with open("data/rbenchv_game.json", "w") as f:
    json.dump(rbenchv, f, indent=4)