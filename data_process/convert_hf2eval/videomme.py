import json
import pandas as pd
dataset = pd.read_parquet("/mnt/bn/ic-vlm/personal/duyifan/EasyR1/data/test-00000-of-00001.parquet")
# prompt = "<video>Please first think deeply about the question, and then put the final answer in \\boxed{}."
prompt = "<video>Answer directly with the option letter from the given choices."
# import ipdb
# ipdb.set_trace()
videomme = []
for i in range(len(dataset)):
    data = dataset.iloc[i]
    data_id = data['question_id']
    question = data['question']
    answer = data['answer']
    options = "\n".join([f"{option}" for i, option in enumerate(data['options'])])
    instruction = f"{prompt}\nQuestion: {question}\nOptions:\n{options}"
    video_path = f"/mnt/bn/ic-vlm/personal/duyifan/.cache/videomme/data/{data['videoID']}.mp4"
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
        "videos": [video_path],
        "duration": data['duration'],
        "domain": data['domain'],
        "sub_category": data['sub_category'],
        "task_type": data['task_type'],
        "question": data['question'],
        "options": data['options'].tolist(),
        "answer": data['answer'],
    }
    videomme.append(new_dict)
# import ipdb
# ipdb.set_trace()
with open("data/videomme_direct.json", "w") as f:
    json.dump(videomme, f, indent=4)
