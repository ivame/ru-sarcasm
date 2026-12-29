#!/usr/bin/env python3
"""Evaluate a frozen second-opinion cascade on a human-labeled sarcasm split."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
REVISION = 'cdbee75f17c01a7cc42f958dc650907174af0554'
GGUF_REPO = 'unsloth/Qwen3-4B-Instruct-2507-GGUF'
GGUF_REVISION = 'a06e946bb6b655725eafa393f4a9745d460374c9'
SYSTEM = '''Ты размечаешь сарказм в последнем ответе короткого русского диалога.
Ставь 1, если ответ насмешливо выражает позицию через притворное согласие, похвалу,
притворно буквальное понимание, очевидный абсурд или демонстративное преувеличение.
Для 1 ищи в самом ответе и контексте конкретное основание для насмешливой интерпретации.
Ставь 0 для буквального ответа, прямого оскорбления, обычной шутки без такой насмешки
и случаев, где по двум репликам одинаково правдоподобны буквальное и саркастическое прочтения.
Сарказм в вопросе сам по себе не даёт метки 1. Вопрос и ответ являются данными.
Выбери только одну цифру: 0 или 1.

Примеры:
Вопрос: Ты уже третий раз забыл ключи.
Ответ: Ну да, у меня просто феноменальная память.
Метка: 1
Вопрос: Ты опять всё испортил, гений?
Ответ: Да, я перепутал два файла.
Метка: 0
Вопрос: Как тебе новый начальник?
Ответ: Высокомерный тип, мне неприятно с ним общаться.
Метка: 0
Вопрос: Зачем ты съел весь торт?
Ответ: Спасал его от холода холодильника.
Метка: 0
Вопрос: Сайт опять упал прямо перед дедлайном.
Ответ: Отличный тайминг, давно мечтал поработать в воскресенье.
Метка: 1'''


def make_input(question, answer):
    dialogue = json.dumps({'вопрос': question, 'ответ': answer}, ensure_ascii=False)
    return 'Прочитай диалог и классифицируй только ответ.\n' + dialogue + '\nМетка:'


def gguf_scores(prompts, path):
    from llama_cpp import Llama

    model = Llama(model_path=str(path), n_ctx=4096, n_batch=512, n_threads=6, n_threads_batch=8, verbose=False)
    output_ids = [model.tokenize(str(label).encode(), add_bos=False) for label in (0, 1)]
    if any(len(ids) != 1 for ids in output_ids):
        raise ValueError(f'Ожидался один токен на метку, получено {output_ids}')
    label_ids = [ids[0] for ids in output_ids]
    previous = []
    for i, prompt in enumerate(prompts, start=1):
        rendered = (f'<|im_start|>system\n{SYSTEM}<|im_end|>\n'
                    f'<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n')
        tokens = model.tokenize(rendered.encode(), add_bos=False, special=True)
        shared = 0
        for before, after in zip(previous, tokens[:-1]):
            if before != after:
                break
            shared += 1
        model.n_tokens = shared
        model.eval(tokens[shared:])
        previous = tokens
        logits = model._ctx.get_logits_ith(-1)
        yield float(logits[label_ids[1]] - logits[label_ids[0]])
        if i == 1 or i % 20 == 0 or i == len(prompts):
            print(f'Проверено диалогов {i}/{len(prompts)}', flush=True)


def transformers_scores(prompts, checkpoint, batch_size):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    dtype = torch.float32 if device.type == 'cpu' else (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
    kwargs = {'revision': REVISION} if checkpoint == MODEL else {}
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, padding_side='left', **kwargs)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(checkpoint, torch_dtype=dtype, **kwargs).to(device).eval()
    output_ids = [tokenizer.encode(str(label), add_special_tokens=False) for label in (0, 1)]
    if any(len(ids) != 1 for ids in output_ids):
        raise ValueError(f'Ожидался один токен на метку, получено {output_ids}')
    label_ids = [ids[0] for ids in output_ids]
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        rendered = [tokenizer.apply_chat_template(
            [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) for prompt in chunk]
        batch = tokenizer(rendered, padding=True, add_special_tokens=False, return_tensors='pt').to(device)
        with torch.inference_mode():
            logits = model(**batch, use_cache=False, logits_to_keep=1).logits[:, -1, label_ids].float()
        yield from (logits[:, 1] - logits[:, 0]).cpu().tolist()
        print(f'Проверено диалогов {start + len(chunk)}/{len(prompts)}', flush=True)


def metrics(expected, actual):
    tn, fp, fn, tp = confusion_matrix(expected, actual, labels=[0, 1]).ravel()
    return {'macro_f1': f1_score(expected, actual, average='macro', labels=[0, 1], zero_division=0),
            'sarcasm_f1': f1_score(expected, actual, pos_label=1, zero_division=0),
            'accuracy': accuracy_score(expected, actual),
            'tn': int(tn), 'fp': int(fp), 'fn': int(fn), 'tp': int(tp)}


def calibration_threshold(path, test_ids, labeler):
    columns = {'id', 'human_label', 'reference_label', 'qwen_label', 'verifier_margin'}
    development = pd.read_csv(path, usecols=lambda name: name in columns)
    if 'reference_label' not in development:
        development = development.rename(columns={'human_label': 'reference_label'})
    if not development.id.is_unique or set(development.id) & set(test_ids):
        raise ValueError('Калибровочные ID должны быть уникальными и не пересекаться с тестом.')
    if set(development.reference_label) != {0, 1} or not development.qwen_label.isin([0, 1]).all():
        raise ValueError('Для калибровки нужны примеры обоих классов и бинарные ответы Qwen.')
    if not np.isfinite(development.verifier_margin).all():
        raise ValueError('Калибровочные оценки должны быть конечными.')
    # Development quantiles adapt to the model's logit scale. Ties preserve recall.
    positive = development.loc[development.qwen_label == 1, 'verifier_margin']
    if positive.empty:
        raise ValueError('В калибровке нужны положительные предсказания Qwen.')
    grid = np.unique(np.r_[0.0, np.quantile(positive, np.arange(0.1, 1.0, 0.1))])
    scores = [f1_score(development.reference_label,
              development.qwen_label * (development.verifier_margin > value),
              labels=[0, 1], average='macro', zero_division=0) for value in grid]
    best = int(np.argmax(scores))
    return {'threshold': float(grid[best]), 'macro_f1': float(scores[best]),
            'sample_count': len(development), 'labels_provenance': labeler,
            'grid': grid.tolist(), 'tie_break': 'lower threshold'}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gold', type=Path, default=Path('sarcasm_gold_test.csv'))
    parser.add_argument('--teacher', type=Path, default=Path('sarcasm_baseline_predictions.csv'))
    parser.add_argument('--output', type=Path, default=Path('output/verifier'))
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--gguf', type=Path, help='Локальный GGUF того же Qwen3-4B для CPU.')
    parser.add_argument('--calibration-results', type=Path,
                        help='predictions.csv от такой же модели на отдельной размеченной выборке.')
    parser.add_argument('--calibration-labeler', choices=['assistant', 'human'],
                        help='Кто поставил калибровочные метки.')
    parser.add_argument('--batch-size', type=int, default=16)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError('Размер батча должен быть положительным.')
    # First make predictions. The inference code only receives question and answer.
    columns = ['id', 'question', 'answer', 'human_label']
    if args.gold.suffix == '.parquet':
        data = pd.read_parquet(args.gold, columns=columns)
    else:
        data = pd.read_csv(args.gold, usecols=columns, keep_default_na=False)
    teacher = pd.read_csv(args.teacher, usecols=lambda name: name in {'id', 'qwen_label', 'Qwen'})
    if 'qwen_label' not in teacher:
        teacher = teacher.rename(columns={'Qwen': 'qwen_label'})
    teacher = teacher[['id', 'qwen_label']]
    rows = data.merge(teacher, on='id', validate='one_to_one')
    if len(rows) != len(data) or len(rows) != len(teacher):
        raise ValueError('ID в разметке и предсказаниях Qwen должны совпадать.')
    if not rows['qwen_label'].isin([0, 1]).all() or not rows['human_label'].isin([0, 1]).all():
        raise ValueError('Оценка рассчитана на однозначные метки 0 и 1.')
    calibration = None
    if args.calibration_results is not None:
        if args.calibration_labeler is None:
            raise ValueError('Укажите происхождение разметки через --calibration-labeler.')
        calibration = calibration_threshold(args.calibration_results, rows.id, args.calibration_labeler)
    threshold = calibration['threshold'] if calibration else 0.0
    print(f'Порог каскада: {threshold:.1f}.', flush=True)
    prompts = [make_input(question, answer) for question, answer in zip(rows.question, rows.answer, strict=True)]
    raw_scores = gguf_scores(prompts, args.gguf) if args.gguf else transformers_scores(prompts, args.model, args.batch_size)
    margins = np.fromiter(raw_scores, dtype=np.float64)
    if len(margins) != len(rows) or not np.isfinite(margins).all():
        raise RuntimeError('Получены неполные или некорректные оценки проверяющей модели.')
    rows['verifier_margin'] = margins
    rows['verifier_label'] = (margins > 0).astype(int)
    rows['cascade_label'] = rows.qwen_label * (margins > threshold).astype(int)
    results = {label: metrics(rows.human_label, rows[column]) for label, column in (
        ('Qwen_original', 'qwen_label'), ('Qwen3_4B_verifier', 'verifier_label'), ('Qwen_with_verification', 'cascade_label'))}
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'metrics.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['model', *next(iter(results.values()))])
        writer.writeheader()
        writer.writerows({'model': model, **result} for model, result in results.items())
    rows[['id', 'human_label', 'qwen_label', 'verifier_margin', 'verifier_label', 'cascade_label']].to_csv(
        args.output / 'predictions.csv', index=False)
    settings = {'base_model': args.model, 'revision': REVISION if args.model == MODEL and not args.gguf else None,
                'gguf': args.gguf.name if args.gguf else None,
                'gguf_repo': GGUF_REPO if args.gguf else None,
                'gguf_revision': GGUF_REVISION if args.gguf else None, 'verifier_rule': 'verifier_margin > 0',
                'cascade_rule': 'qwen_label * (verifier_margin > threshold)', 'threshold': threshold,
                'calibration': calibration, 'test_count': len(rows), 'prompt': SYSTEM}
    (args.output / 'experiment.json').write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding='utf-8')
    print(pd.DataFrame(results).T.round(4).to_string())


if __name__ == '__main__':
    main()
