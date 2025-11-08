import datasets
import tqdm
import json
import random
random.seed(42)
wikiart_hf = datasets.load_dataset("/mnt/bn/ic-vlm/personal/duyifan/data/wikiart")['train'].shuffle(seed=42)
author_name = json.load(open("/mnt/bn/ic-vlm/personal/duyifan/data/wikiart/dataset_infos.json", "r"))['huggan--wikiart']['features']['artist']['names']
# import ipdb
# ipdb.set_trace()
wikiart = []
english_template = ["Please think step by step and state the artist of this picture. Put the answer in \\boxed{} in lower case.", "Please analyze the picture carefully. Who is the author of this artwork? Put the answer in \\boxed{} in lower case.", "Please break down the characteristics of the artwork in the picture step by step, and then determine the artist of this work. Put the answer in \\boxed{} in lower case.", "Please analyze the feature of this picture carefully and finally answer: Who is the author of this painting? Put the answer in \\boxed{} in lower case.",  "You need to think deeply and then state the author of the artwork in the picture. Put the answer in \\boxed{} in lower case.", "Who is the author of this artwork? Put the answer in \\boxed{} in lower case after thinking deeply.", "Explore the content of the picture in depth and put the author's name of the artwork in the picture accurately in \\boxed{} in lowercase.", "Who is the author this artwork? Carefully examine the clues in the picture and put the answer in \\boxed{} in lower case after thinking."] 

for i in tqdm.trange(40000):
    data = wikiart_hf[i]
    data_id = str(i)
    # question = random.choice(english_template)
    question = "Who is the author of this artwork?"
    answer = author_name[int(data['artist'])]
    if answer == "Unknown Artist":
        continue
    images = []
    pil_image = data['image'].convert("RGB")
    if pil_image.width < 28 or pil_image.height < 28:
        continue
    pil_image.save(f'/mnt/bn/ic-vlm/personal/duyifan/data/wikiart_images/{i}_image.jpg')
    images.append(f'/mnt/bn/ic-vlm/personal/duyifan/data/wikiart_images/{i}_image.jpg')
    messages = [
        {
            "content": question,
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
    wikiart.append(new_dict)
with open("data/wikiart.json", "w") as f:
    json.dump(wikiart, f, indent=4)