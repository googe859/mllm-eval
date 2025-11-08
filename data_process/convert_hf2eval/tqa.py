import datasets
import tqdm
import json
tqa_hf = datasets.load_dataset("/mnt/bn/ic-vlm/personal/duyifan/data/TQA")['train']
# import ipdb
# ipdb.set_trace()
tqa = []
for i, data in enumerate(tqdm.tqdm(tqa_hf)):
    data_id = str(i)
    question = data['question']
    answer = ["A", "B", "C", "D"][data['answer']]
    text_options = "\n".join([f"{chr(65 + i)}. {option}" for i, option in enumerate(data['options'])])
    instruction = f"Question: {question}\nChoices: {text_options}"
    images = []
    pil_image = data['image'].convert("RGB")
    if pil_image.width < 28 or pil_image.height < 28:
        continue
    pil_image.save(f'/mnt/bn/ic-vlm/personal/duyifan/data/tqa_images/{i}_image.jpg')
    images.append(f'/mnt/bn/ic-vlm/personal/duyifan/data/tqa_images/{i}_image.jpg')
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
        "question": question,
        "messages": messages,
        "images": images,
        "answer": answer
    }
    tqa.append(new_dict)
with open("data/tqa.json", "w") as f:
    json.dump(tqa, f, indent=4)