"""Script to use ModernBERT to train classifier to recognize styles"""

import os 
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))

import random, argparse
import pandas as pd 
from time import time

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score

import torch
from transformers import Trainer, TrainingArguments
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from Code.utils.data_util import  * 
from Code.utils.prompt_util import  * 
from Code.utils.model_util import *
from Code.utils.helpers import * 

logger = setup_logger(__name__)

def arugmentParser():
    parser = argparse.ArgumentParser()

    # Data
    parser.add_argument('--data_path', type=str, default='Data/style/style_cls_train', help='Path to data')
    parser.add_argument('--data_file', type=str, default='hatexplain_orig_train_cls_output.csv',
                        help='Training data filename')
    parser.add_argument('--label_map_file', type=str, 
                        default="./Data/style/cls_label_map.json", 
                        help='Path to Label mapping Json file')
    parser.add_argument('--test_size', type=float, default=0.2, help='Test size')
    # Model 
    parser.add_argument('--model_id', type=str, default="google-bert/bert-base-uncased", help='Model name')
    parser.add_argument('--model_max_length', type=int, default=384, help='Max length of input sequence')
    # Training args
    parser.add_argument('--num_epochs', type=int, default=5, help='Number of epochs')
    parser.add_argument('--learning_rate', type=float, default=5e-5, help='Learning rate')
    parser.add_argument('--optimizer', type=str, default="adamw_torch_fused", help='Optimizer')

    # Save
    parser.add_argument('--save_path', type=str, 
                        default="./Model/checkpoints/judge/style_cls",
                        help='Save model')

    parser.add_argument('--seed', type=int, default=42, help='Random seed')

    return parser.parse_args()


def compute_metrics(eval_pred):
    """ Compute F1 scores during evaluation
    """
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    f1 = f1_score(labels, predictions, average='macro')
    acc = accuracy_score(labels, predictions)
    
    return {"f1": float(f1) if f1 == 1 else f1, "accuracy": acc }


if __name__ == '__main__': 
    logger.info("RUNNING STYLE_CLS_TRAINER.PY SCRIPT")
    logger.info(f" Is CUDA available: {torch.cuda.is_available()}")

    args = arugmentParser()
    seed = args.seed
    model_id = args.model_id

    # Load and process data 
    domain = args.data_file.split('_')[0]
    label_map = load_json(args.label_map_file)

    data_path = concat_path(args.data_path, args.data_file)
    data = pd.read_csv(data_path).sample(frac=1, random_state=seed)

    assert set(['text', 'label']).issubset(data.columns), \
        "Data must have 'text' and '' columns"

    data['labels'] = data['label'].apply(lambda x: label_map[x])
    data = data[['text', 'labels', 'label']]

    train, val = train_test_split(data, 
                                  test_size=args.test_size, 
                                  random_state=seed, 
                                  stratify=data['label']
                                  )

    logger.info(
        f"\nTrain set has {len(train)} samples\nVal   set has {len(val)} samples"
    )
    logger.info(f"Train set distribution:\n{train['label'].value_counts()}")
    logger.info(f"Val   set distribution:\n{val['label'].value_counts()}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
    tokenizer.model_max_length = args.model_max_length

    def map_tokenizer(batch): 
        return tokenizer(batch['text'], padding='max_length', truncation=True, return_tensors='pt')
    
    # Process data for text
    train_dataset = Dataset.from_pandas(train)
    val_dataset   = Dataset.from_pandas(val)

    train_dataset = train_dataset.map(map_tokenizer, batched=True, 
                                    remove_columns=['text', '__index_level_0__', 'label'], 
                                    ) 
    val_dataset   = val_dataset.map(map_tokenizer, batched=True, 
                                    remove_columns=['text', '__index_level_0__', 'label'])
    logger.info(train_dataset)

    # Prepare model labels - useful for inference
    labels = train['label'].unique().tolist()
    num_labels = len(labels)
    # label2id, id2label = dict(), dict()
    # for i, label in enumerate(labels):
    #     label2id[label] = str(i)
    #     id2label[str(i)] = label

    # Load model    
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id, 
        num_labels=num_labels, 
        # label2id=label2id,
        # id2label=id2label
        )

    # Training arguments
    training_args = TrainingArguments(
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        output_dir='Output/cache',
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_epochs,
        optim=args.optimizer,
        # Logging 
        logging_strategy='epoch',
        logging_dir='Output/logs',
        eval_strategy='epoch',
        save_strategy='epoch',
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model='f1',
        # report 
        report_to='none',
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics
    )

    trainer.train()

    # Save model
    model_name = args.model_id.split('/')[-1]
    data_name = strip_extension(args.data_file)

    save_path = concat_path(args.save_path, data_name)
    check_and_create_directory(save_path)
    full_path = concat_path(save_path, model_name)
    logger.info(f"Save model at:\n{full_path}")

    trainer.save_model(full_path)

    logger.info("DONE")