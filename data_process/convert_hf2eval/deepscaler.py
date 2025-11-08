import json
import pandas as pd
import random
random.seed(42)
dataset = json.load(open("/mnt/bn/ic-vlm/personal/duyifan/data/DeepScaleR-Preview-Dataset/deepscaler.json"))
# import ipdb
# ipdb.set_trace()
deepscaler = []
for i in range(len(dataset)):
    data = dataset[i]
    data_id = str(i)
    question = data['problem']
    answer = data['answer']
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
        "messages": messages,
        "answer": data['answer'],
        "solution": data['solution']
    }
    deepscaler.append(new_dict)
deepscaler_6k = random.sample(dataset, 6000)
with open("/mnt/bn/ic-vlm/personal/duyifan/data/DeepScaleR-Preview-Dataset-6k/deepscaler_6k.json", "w") as f:
    json.dump(deepscaler_6k, f, indent=4)
# with open("data/deepscaler.json", "w") as f:
#     json.dump(deepscaler, f, indent=4)
