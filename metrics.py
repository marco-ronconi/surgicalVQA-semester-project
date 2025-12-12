import torch
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, average_precision_score, confusion_matrix
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import re

def _norm_text(s: str) -> str:
    """Lower text and remove extra whitespace."""
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s

def calculate_accuracy(y_true: list, y_pred: list) -> float:
    """
    Calculate accuracy score.
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
    """
    return accuracy_score(y_true, y_pred)

def calculate_classwise_accuracy(y_true: list, y_pred: list) -> list:
    """
    Calculate class-wise accuracy.
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
    """
    cm = confusion_matrix(y_true, y_pred)
    class_accuracies = cm.diagonal()/cm.sum(axis=1)
    return class_accuracies

def calculate_precision_recall_f1score(y_true: list, y_pred: list, average: str = 'macro') -> tuple:
    """
    Calculate precision, recall, and F1-score.
    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        average (str): Type of averaging to perform on the data. Options are 'micro', 'macro', 'weighted'.
    """
    precision = precision_score(y_true, y_pred, average=average)
    recall = recall_score(y_true, y_pred, average=average)
    f1 = f1_score(y_true, y_pred, average=average)
    return precision, recall, f1

def calculate_average_precision(y_true: list, y_scores: list) -> float:
    """
    Calculate average precision score.
    Args:
        y_true: True binary labels.
        y_scores: Target scores.
    """
    return average_precision_score(y_true, y_scores)

def calculate_top_k_accuracy(y_true: list, y_scores: list, k: int = 5) -> float:
    """
    Calculate top-k accuracy.
    Top-k accuracy measures the proportion of samples for which the true label is among the model’s top k predicted classes.
    Args:
        y_true: True labels.
        y_scores: Predicted scores (logits or probabilities).
        k (int): The 'k' in top-k accuracy.
    """
    top_k_preds = torch.topk(torch.tensor(y_scores), k, dim=1).indices
    correct = 0
    for i in range(len(y_true)):
        if y_true[i] in top_k_preds[i]:
            correct += 1
    return correct / len(y_true)

def calculate_bleu(references: list, hypotheses: list, max_n: int = 4, smoothing: bool = True) -> float:
    """
    Calculate BLEU
    Args:
        references: true answers
        hypotheses: predicted answers
        max_n: max value of n for n-grams to consider
        smoothing: whether to use smoothing to avoid zero BLEU score for some n-grams
    """
    assert len(hypotheses) == len(references), "True answers and generated ones must be the same number"

    refs_tok = []
    for ref in references:
        if isinstance(ref, str):
            refs_tok.append([_norm_text(ref).split()])
        else:
            refs_tok.append([_norm_text(r).split() for r in ref])
    
    hyps_tok = [_norm_text(h).split() for h in hypotheses]

    weights = tuple([1.0 / max_n] * max_n)
    smooth_fn = SmoothingFunction().method4 if smoothing else None

    return corpus_bleu(refs_tok, hyps_tok, weights=weights, smoothing_function=smooth_fn)

def calculate_rouge_l(references: list, hypotheses: list, use_stemmer: bool = True) -> float:
    """
    Calculate ROUGE-L
    It uses Longest Common Subsequence (LCS) to evaluate how much two sentenced are similar.
    Args:
        references: true answers
        hypotheses: predicted answers
        use_stemmer: whether to aplly stemming. Eg. “grasp” -> “grasping”, “grasped” -> “grasp”
    """
    assert len(hypotheses) == len(references), "True answers and generated ones must be the same number"
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=use_stemmer)

    f_sum = 0.0
    for hyp, ref in zip(hypotheses, references):
        hyp = _norm_text(hyp)

        if isinstance(ref, str):
            ref = _norm_text(ref)
            best = scorer.score(ref, hyp)['rougeL'].fmeasure
        else:
            best = 0.0
            for r in ref:
                r = _norm_text(r)
                score = scorer.score(r, hyp)['rougeL'].fmeasure
                if score > best:
                    best = score
        f_sum += best

    return f_sum / max(1, len(hypotheses))

def calculate_bleu_rouge(references: list, hypotheses: list, max_n: int = 4, smoothing: bool = True, use_stemmer: bool = True) -> dict:
    """
    Calculate both BLEU and ROUGE-L
    """
    bleu = calculate_bleu(references, hypotheses, max_n=max_n, smoothing=smoothing)
    rougeL = calculate_rouge_l(references, hypotheses, use_stemmer=use_stemmer)
    return {"BLEU": bleu, "ROUGE-L": rougeL}