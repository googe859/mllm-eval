import datasets
from tqdm import tqdm
import json
import io
from PIL import Image
sci_hf = datasets.load_dataset('/mnt/bn/ic-vlm/personal/duyifan/data/knowledge/unseen_data/easyr1_noduplicate1')['train']
# import ipdb
# ipdb.set_trace()
print(sci_hf)
sci = []
for data in tqdm(sci_hf):
    data_id = data['id']
    question = data['problem']
    answer = data['answer']
    instruction = f"Question: {question}"
    images = []
    image_file = io.BytesIO(data['images'][0]['bytes'])
    pil_image = Image.open(image_file).convert("RGB")
    width, height = pil_image.size
    if width < 28:
        pil_image = pil_image.resize((28, height))
        print(data['id'])
    if height < 28:
        pil_image = pil_image.resize((width, 28))
        print(data['id'])
    if width > 1024:
        pil_image = pil_image.resize((1024, height))
        print(data['id'])
    if height > 1024:
        pil_image = pil_image.resize((width, 1024))
        print(data['id'])
    pil_image.save(f'/mnt/bn/ic-vlm/personal/duyifan/data/knowledge/sci_images/{data["id"]}_image.jpg')
    images.append(f'/mnt/bn/ic-vlm/personal/duyifan/data/knowledge/sci_images/{data["id"]}_image.jpg')
    messages = [
        {
            "content": "<image>",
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
    }
    sci.append(new_dict)
with open("data/scientific_name_noduplicate1_train.json", "w") as f:
    json.dump(sci, f, indent=4)