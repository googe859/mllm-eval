import json
from transformers import AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
import tqdm
from vllm import LLM, SamplingParams
from vllm.utils import FlexibleArgumentParser

def load_dataset(raw_dataset, processor, modality, system_prompt, pre_prompt, after_prompt, hdfs):
    inputs = []
    print(f"Loading {len(raw_dataset)} examples...")
    for data in tqdm.tqdm(raw_dataset):
        # 检查是否存在images字段
        has_images = 'images' in data and data['images']
        if pre_prompt:
            data['messages'][0]['content'] = pre_prompt + data['messages'][0]['content']
        if after_prompt:
            data['messages'][0]['content'] = data['messages'][0]['content'] + after_prompt
        if has_images:
            if hdfs:
                data['images'] = [ele.replace("bn/ic-vlm/personal", "hdfs") for ele in data['images']]
            # 处理包含图片的情况
            text_parts = data['messages'][0]['content'].split("<image>")
            content = []
            for i in range(len(data['images'])):
                if i < len(text_parts):
                    if text_parts[i].strip():
                        content.append({
                            "type": "text",
                            "text": text_parts[i].strip()
                        })
                content.append({
                    "type": "image",
                    "image": data['images'][i]
                })
            # 添加最后一段文本（如果存在）
            if len(text_parts) > len(data['images']) and text_parts[-1].strip():
                content.append({
                    "type": "text",
                    "text": text_parts[-1].strip()
                })
        else:
            # 处理纯文本情况
            content = [{
                "type": "text",
                "text": data['messages'][0]['content']
            }]
            
        messages = [
            {
                "role": "user",
                "content": content
            }
        ]
        if system_prompt:
            messages.insert(0, {"role": "system", "content": system_prompt})

        try:
            prompt = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True)
        except AttributeError:
            prompt_lines = []
            for msg in messages:
                role = msg["role"].upper()
                content = msg["content"]
                if isinstance(content, list):
                    parts = []
                    for item in content:
                        if isinstance(item, dict):
                            parts.append(item.get("text") or item.get("type", ""))
                        else:
                            parts.append(str(item))
                    content = "\n".join(parts)
                prompt_lines.append(f"{role}:\n{content}")
            prompt_lines.append("ASSISTANT:\n")
            prompt = "\n\n".join(prompt_lines)
        try:
            if has_images:
                image_data, _ = process_vision_info(messages)
                inputs.append({"prompt": prompt, "multi_modal_data":{modality: image_data}})
            else:
                inputs.append({"prompt": prompt})
        except:
            print(f"Error processing example: {data['id']}")
            continue
    return inputs

def main(args):
    processor = AutoProcessor.from_pretrained(args.model_name_or_path)
    raw_dataset = json.load(open(args.input_file))
    if 0 <= args.start < 1:
        args.start = int(len(raw_dataset)*args.start)
    if 0 < args.end <= 1:
        args.end = int(len(raw_dataset)*args.end)
    raw_dataset = raw_dataset[int(args.start):int(args.end)]
    inputs = load_dataset(raw_dataset, processor, args.modality, args.system_prompt, args.pre_prompt, args.after_prompt, args.hdfs)
    llm = LLM(
        model=args.model_name_or_path,
        trust_remote_code=True,
        tensor_parallel_size=args.tp,
        limit_mm_per_prompt={"image": 10, "video": 2},
        enforce_eager=True,
        max_num_seqs=args.max_num_seqs,
        # mm_processor_kwargs={
        #     "min_pixels": 28 * 28,
        #     "max_pixels": 262144,
        # },
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    sampling_params = SamplingParams(temperature=args.temperature,
                                     top_p=args.top_p,
                                     top_k=args.top_k,
                                     n=args.n,
                                     max_tokens=args.max_new_tokens,
                                     stop_token_ids=[tokenizer.eos_token_id] + tokenizer.additional_special_tokens_ids)

    outputs = llm.generate(inputs, sampling_params=sampling_params)

    # for o in outputs:
    #     generated_text = o.outputs[0].text
    #     print(generated_text)

    with open(args.save_name, "w", encoding="utf-8") as f:
        for i in range(len(outputs)):
            question = raw_dataset[i]["question"] if "question" in raw_dataset[i].keys() else raw_dataset[i]["messages"][0]["content"]
            new_dict = {
                "id": raw_dataset[i]["id"],
                "question": question,
                "answer": raw_dataset[i]["messages"][1]["content"],
                "response": [outputs[i].outputs[j].text for j in range(len(outputs[i].outputs))]
            }
            # 把raw_dataset中的字段加入到new_dict中
            for key in raw_dataset[i]:
                if key not in new_dict:
                    new_dict[key] = raw_dataset[i][key]
            f.write(json.dumps(new_dict, ensure_ascii=False) + "\n")
if __name__ == "__main__":
    parser = FlexibleArgumentParser(
        description='Demo on using vLLM for offline inference with '
        'vision language models for text generation')
    parser.add_argument('--model-name-or-path', type=str)
    parser.add_argument('--input-file', type=str)
    parser.add_argument('--save-name', type=str)
    parser.add_argument('--modality', type=str, default="image")
    parser.add_argument('--temperature', type=float, default=0.95)
    parser.add_argument('--top-p', type=float, default=0.7)
    parser.add_argument('--top-k', type=int, default=50)
    parser.add_argument('--n', type=int, default=1)
    parser.add_argument('--max-new-tokens', type=int, default=1024)
    parser.add_argument('--repetition-penalty', type=float, default=1.0)
    parser.add_argument('--tp', type=int, default=8)
    parser.add_argument('--start', type=float, default=0)
    parser.add_argument('--end', type=float, default=1000000)
    parser.add_argument('--system-prompt', type=str, default="")
    parser.add_argument('--pre-prompt', type=str, default="")
    parser.add_argument('--after-prompt', type=str, default="")
    parser.add_argument('--hdfs', type=int, default=0)
    parser.add_argument('--max-num-seqs', type=int, default=100)
    

    args = parser.parse_args()
    main(args)
