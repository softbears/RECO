from __future__ import annotations

import torch
import torch.nn.functional as F


def log_odds(logits):
    return logits[:, 1] - logits[:, 0]


def bernoulli_entropy(probability, eps=1e-6):
    p = probability.clamp(eps, 1 - eps)
    return -(p * p.log() + (1 - p) * (1 - p).log())


def bernoulli_kl(reference, approximation, eps=1e-6):
    """KL(reference || approximation), elementwise."""
    p = reference.clamp(eps, 1 - eps)
    q = approximation.clamp(eps, 1 - eps)
    return p * (p.log() - q.log()) + (1 - p) * (
        (1 - p).log() - (1 - q).log())


def balanced_bce(logit, target, prior, eps=1e-4):
    target_mean = target.detach().mean().clamp(eps, 1 - eps)
    prior = prior.detach().clamp(eps, 1 - eps)
    w_pos = prior / target_mean
    w_neg = (1 - prior) / (1 - target_mean)
    return -(w_pos * target * F.logsigmoid(logit) +
             w_neg * (1 - target) * F.logsigmoid(-logit)).mean()


def reco_loss(logits_a, logits_b, logits_c, y_a, y_b, lam,
              entropy_a=1., entropy_b=1.):
    """Full RECO objective with balanced supervision and both recovery terms."""
    n = len(logits_a)
    k = lam.reshape(n)
    za, zc = log_odds(logits_a), log_odds(logits_c)
    zb = log_odds(logits_b)
    if len(zb) == 1:
        zb = zb.expand(n)
        y_b = y_b.expand(n)
    pa = torch.sigmoid(k * za)
    qa = torch.sigmoid(zc - (1 - k) * zb)
    pb = torch.sigmoid((1 - k) * zb)
    qb = torch.sigmoid(zc - k * za)
    kl_a, kl_b = bernoulli_kl(qa, pa).mean(), bernoulli_kl(qb, pb).mean()
    h_a, h_b = bernoulli_entropy(qa).mean(), bernoulli_entropy(qb).mean()
    rev_a, rev_b = kl_a + entropy_a * h_a, kl_b + entropy_b * h_b
    target = k * y_a.float() + (1 - k) * y_b.float()
    cls = balanced_bce(zc, target, y_a.float().mean())
    total = cls + rev_a + rev_b
    return total, {"loss_c": cls, "loss_rev_a": rev_a,
                   "loss_rev_b": rev_b,
                   "kl_a": kl_a, "kl_b": kl_b,
                   "entropy_a": h_a, "entropy_b": h_b}


def mbls_loss(logits, target, margin=10., alpha=.1):
    """Margin-based label smoothing (MbLS): CE + alpha * L1 margin.

    This is the classification form of the original ``LogitMarginL1`` loss.
    For every sample it penalizes class logits whose distance from the largest
    logit exceeds ``margin``.
    """
    loss_ce = F.cross_entropy(logits, target)
    max_values = logits.max(dim=1, keepdim=True).values
    loss_margin = F.relu(max_values - logits - margin).mean()
    total = loss_ce + alpha * loss_margin
    zero = total.detach() * 0.
    return total, {"loss_c": loss_ce, "loss_margin": loss_margin,
                   "loss_rev_a": zero, "loss_rev_b": zero}


def bsce_gra_loss(logits, target, gamma=1., norm=1.):
    """Brier-score weighted cross entropy with detached GRA weights.

    This follows ``BSCELossGra`` from BSCE-GRA.  RECO uses a batch mean so the
    objective scale remains independent of batch size.
    """
    log_probability = F.log_softmax(logits, dim=-1)
    probability = log_probability.exp()
    target_one_hot = F.one_hot(target, num_classes=logits.shape[-1]).to(
        dtype=probability.dtype)
    with torch.no_grad():
        weight = torch.linalg.vector_norm(
            target_one_hot - probability, ord=norm, dim=1).pow(gamma)
    nll = -log_probability.gather(1, target[:, None]).squeeze(1)
    total = (weight * nll).mean()
    zero = total.detach() * 0.
    return total, {"loss_c": total, "loss_ce": nll.mean(),
                   "loss_bsce_weight": weight.mean(),
                   "loss_rev_a": zero, "loss_rev_b": zero}


def scvrm_loss(clean_logits, target, vicinal_logits, vicinal_targets,
                smoothing):
    """SCVRM risk over labelled and distance-smoothed vicinal samples."""
    clean = F.cross_entropy(clean_logits, target)
    vicinal = -(vicinal_targets * F.log_softmax(
        vicinal_logits, dim=1)).sum(dim=1).mean()
    vicinal_ratio = len(vicinal_logits) / len(clean_logits)
    total = (clean + vicinal_ratio * vicinal) / (1. + vicinal_ratio)
    zero = total.detach() * 0.
    return total, {"loss_c": total, "loss_clean": clean,
                   "loss_vicinal": vicinal,
                   "scvrm_smoothing": smoothing.mean(),
                   "loss_rev_a": zero, "loss_rev_b": zero}


def acls_loss(logits, target, pos_lambda=1., neg_lambda=.1,
              alpha=.1, margin=10.):
    """ACLS classification loss, adapted from ACLS-main/calibrate/losses/acls.py.

    Preserve the upstream equality mask (including tied maxima) and detached
    maximum in the negative penalty. Class count comes from the model output.
    """
    loss_ce = F.cross_entropy(logits, target)
    batch_size, num_classes = logits.shape
    if num_classes < 2:
        raise ValueError("ACLS requires at least two classes.")
    maximum = logits.max(dim=1, keepdim=True).values
    indicator = (maximum.detach() == logits.detach()).to(logits.dtype)
    positive = (indicator * F.relu(maximum - margin).square()).sum() / batch_size
    negative = ((1. - indicator) *
                F.relu(maximum.detach() - logits - margin).square()).sum()
    negative = negative / (batch_size * (num_classes - 1))
    regularizer = pos_lambda * positive + neg_lambda * negative
    total = loss_ce + alpha * regularizer
    zero = total.detach() * 0.
    return total, {"loss_c": loss_ce, "loss_ce": loss_ce,
                   "loss_acls_reg": regularizer,
                   "loss_rev_a": zero, "loss_rev_b": zero}
