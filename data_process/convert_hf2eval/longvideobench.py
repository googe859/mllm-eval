import json
dataset = [json.loads(line) for line in open("/global_data/pretrain_intern/duyifan/dataset/LongVideoBench/lvb_val_square.jsonl", 'r').readlines()]
# prompt = "<video>Please first think deeply about the question, and then put the final answer in \\boxed{}."
prompt = "<video>Answer directly with the option letter from the given choices."
# import ipdb
# ipdb.set_trace()
longvideobench = []
for data in dataset:
    data_id = data['question_id']
    question = data['question']
    answer = data['answer']
    options = "\n".join([f"{chr(65 + i)}. {option}" for i, option in enumerate(data['candidates'])])
    instruction = f"{prompt}\nQuestion: {question}\nOptions:\n{options}"
    video_path = f"/global_data/pretrain_intern/duyifan/dataset/LongVideoBench/videos/{data['video']}"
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
        "topic_category": data['topic_category'],
        "question_category": data['question_category'],
        "level": data['level'],
        "duration_group": data['duration_group'],
        "starting_timestamp_for_subtitles": data['starting_timestamp_for_subtitles'],
        "duration": data['duration'],
        "view_count": data['view_count'],
        "question": data['question'],
        "candidates": data['candidates'],
        "answer": data['answer'],
    }
    longvideobench.append(new_dict)
with open("data/longvideobench_direct.json", "w") as f:
    json.dump(longvideobench, f, indent=4)
