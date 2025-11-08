import datasets
import tqdm
import json
mmmu_pro_vision_hf = datasets.load_dataset('/data_train/mm_intern/duyifan/dataset/MMMU_Pro', 'vision')['test']
mmmu_pro_10_hf = datasets.load_dataset('/data_train/mm_intern/duyifan/dataset/MMMU_Pro', 'standard (10 options)')['test']
mmmu_pro_vision = []
thought_prompt = "Please first think deeply about the question, and then put the final answer in \boxed{}."
# cot_prompt = "Please first conduct reasoning, and then answer the question and provide the correct option letter, e.g., A, B, C, D, at the end."
# cot_prompt2 = "Answer the following multiple-choice question. The last line of your response should be of the following format: 'Answer: $LETTER' (without quotes) where LETTER is one of the options. Think step by step before answering."
# direct_prompt = "Answer directly with the option letter from the given choices."
for i in tqdm.trange(len(mmmu_pro_vision_hf)):
    data = mmmu_pro_vision_hf[i]
    data_id = data['id']
    answer = data['answer']
    # pil_image = data["image"].convert("RGB")
    # pil_image.save(f'/data_train/mm_intern/duyifan/dataset/MMMU_Pro_vision_images/{data["id"]}.jpg')
    instruction = f"<image>{thought_prompt}"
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
        "options": eval(data['options']),
        "answer": data['answer'],
        "images": [f'/data_train/mm_intern/duyifan/dataset/MMMU_Pro_vision_images/{data["id"]}.jpg'],
        "img_type": mmmu_pro_10_hf[i]['img_type'],
        "topic_difficulty": mmmu_pro_10_hf[i]['topic_difficulty'],
        "subject": data['subject'],
    }
    mmmu_pro_vision.append(new_dict)
with open("data/MMMU_Pro_vision_thought.json", "w") as f:
    json.dump(mmmu_pro_vision, f, indent=4)