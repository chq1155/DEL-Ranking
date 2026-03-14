import torch
import pyro
from pyro.infer.elbo import ELBO
from pyro.infer.util import torch_item
from pyro.util import warn_if_nan
from pyro.distributions.util import is_identically_zero
from pyro.infer.enum import get_importance_trace
from pyro.infer.util import get_dependent_plate_dims, is_validation_enabled, torch_sum
from pyro.util import check_if_enumerated, warn_if_nan
import torch.nn.functional as F
import torch.nn as nn

class LambdaRankLoss(torch.nn.Module):
    def __init__(self, 
                 ndcg_at_k=48, 
                 eps=1e-8, 
                 listmle_weight=1.0,
                 temperature=1.0,
                 lambda_contrast = 0.001,
                 margin = 0.001,):
        super().__init__()
        self.ndcg_at_k = ndcg_at_k
        self.eps = eps
        self.listmle_weight = listmle_weight
        self.temperature = temperature
        self.lambda_contrast = lambda_contrast
        self.margin = margin

        self.register_buffer('log_ranks', torch.log2(torch.arange(1, ndcg_at_k + 1, dtype=torch.float) + 1))

    def listmle_loss(self, y_pred, y_true, temperature=1.0, eps=1e-10):
        min_length = min(y_pred.size(-1), y_true.size(-1))
        y_pred = y_pred[..., :min_length]
        y_true = y_true[..., :min_length]

        sorted_pred, indices = y_pred.sort(descending=True, dim=-1)
        sorted_true = torch.gather(y_true, dim=-1, index=indices)
        pos_pred = torch.cat([sorted_pred, torch.zeros_like(sorted_pred[..., :1])], dim=-1)
        pos_true = torch.cat([sorted_true, torch.zeros_like(sorted_true[..., :1])], dim=-1)
        
        exp_terms = torch.exp(pos_pred - pos_pred[..., :1])
        sum_exp_terms = torch.sum(exp_terms, dim=-1)
        log_sum_exp = torch.log(sum_exp_terms + self.eps)
        
        listmle = torch.sum(log_sum_exp - pos_true)
        return listmle

    def improved_listmle_loss(self, 
                              scores, 
                              ground_truth, 
                              temperature=1.0, 
                              lambda_contrast=0.01, 
                              margin=0.001):
    
        # Original ListMLE loss
        sorted_truth, indices = torch.sort(ground_truth, descending=True)
        sorted_scores = scores[indices]
        
        max_score = torch.max(sorted_scores)
        exp_scores = torch.exp((sorted_scores - max_score) / temperature)
        cum_sum_exp_scores = torch.cumsum(exp_scores, dim=0)
        
        likelihood = exp_scores / (cum_sum_exp_scores + 1e-10)
        log_likelihood = torch.log(likelihood + 1e-10)
        
        listmle_loss = -torch.mean(log_likelihood)
        
        # listmle_loss = self.listmle_loss(scores, ground_truth, temperature=temperature, eps=1e-10)
        
        # Contrastive loss term
        pairwise_diff = scores.unsqueeze(1) - scores.unsqueeze(0)
        ground_truth_diff = ground_truth.unsqueeze(1) - ground_truth.unsqueeze(0)
        mask = (ground_truth_diff > 0).float()
        
        contrastive_loss = torch.mean(
            torch.sum(
                mask * torch.clamp(margin - pairwise_diff, min=0),
                dim=(0, 1)
            )
        )
        
        total_loss = listmle_loss + lambda_contrast * contrastive_loss
        
        return total_loss

    def forward(self, y_pred, y_true):
        device = y_pred.device
        batch_size = y_pred.shape[0]
        
        effective_k = min(self.ndcg_at_k, batch_size)
        log_ranks = self.log_ranks[:effective_k].to(device)

        y_pred = y_pred / self.temperature

        y_pred = torch.where(torch.isnan(y_pred) | torch.isinf(y_pred), torch.zeros_like(y_pred), y_pred)
        
        gains = F.softplus(y_true) + self.eps

        soft_ranks = torch.argsort(-y_pred).argsort().float() + 1
        discounts = 1.0 / (torch.log2(soft_ranks + 1) + self.eps)

        dcg = torch.sum(gains * discounts)

        ideal_gains, _ = torch.sort(gains, descending=True)
        ideal_dcg = torch.sum(ideal_gains[:effective_k] / (log_ranks + self.eps))

        ndcg = dcg / (ideal_dcg + self.eps)

        gain_diff = gains.unsqueeze(1) - gains.unsqueeze(0)
        discount_diff = discounts.unsqueeze(1) - discounts.unsqueeze(0)
        delta_ndcg = torch.abs(gain_diff * discount_diff) / (ideal_dcg + self.eps)

        score_diff = y_pred.unsqueeze(1) - y_pred.unsqueeze(0)
        exp_neg_diff = torch.exp(-torch.abs(score_diff))
        grad_coeff = exp_neg_diff / (1 + exp_neg_diff)
            
        lambdas = torch.zeros_like(y_pred)
        lambda_update = delta_ndcg * grad_coeff
        lambdas = lambda_update.sum(dim=1) - lambda_update.sum(dim=0)

        lambda_loss = -torch.sum(lambdas * y_pred)

        # listmle_loss = self.listmle_loss(y_pred, y_true) # version1
        listmle_loss = self.improved_listmle_loss(y_pred, 
                                                  y_true, 
                                                  temperature=self.temperature,
                                                  lambda_contrast=self.lambda_contrast,
                                                  margin=self.margin)


        total_loss = lambda_loss + self.listmle_weight * listmle_loss

        return total_loss

    @torch.no_grad()
    def compute_lambdas(self, y_pred, y_true):
        return self.forward(y_pred, y_true)
    

class LambdaRankELBO(ELBO):
    def __init__(self, 
                num_particles=1, 
                ndcg_at_k=32, 
                lambda_w=0.1, 
                act_w=1.0,
                listmle_weight=0.1,
                temperature=1.0,
                lambda_contrast=0.0,
                margin=0.5,):
        super().__init__(num_particles=num_particles)
        self.lambda_rank = LambdaRankLoss(
                ndcg_at_k=ndcg_at_k, 
                eps=1e-8, 
                listmle_weight=listmle_weight,
                temperature=temperature,
                lambda_contrast=lambda_contrast,
                margin=margin,
        )
        self.lambda_w = lambda_w
        self.act_w = act_w
        self.scale = 1
        self.act_loss = nn.L1Loss()

    def _get_trace(self, model, guide, args, kwargs):
        """
        Returns a single trace from the guide, and the model that is run
        against it.
        """
        model_trace, guide_trace = get_importance_trace(
            "flat", self.max_plate_nesting, model, guide, args, kwargs
        )
        if is_validation_enabled():
            check_if_enumerated(guide_trace)
        return model_trace, guide_trace

    def loss(self, model, guide, *args, **kwargs):
        """
        :returns: returns an estimate of the ELBO combined with LambdaRank loss
        :rtype: float

        Evaluates the ELBO with an estimator that uses num_particles many samples/particles,
        and combines it with the LambdaRank loss.
        """
        elbo = 0.0
        target_rank_loss = 0.0
        matrix_rank_loss = 0.0
        pred_act_loss = 0.0
        consistency_diff = 0.0
        for model_trace, guide_trace in self._get_traces(model, guide, args, kwargs):
            elbo_particle = torch_item(model_trace.log_prob_sum()) - torch_item(
                guide_trace.log_prob_sum()
            )
            elbo += elbo_particle / self.num_particles
            
            # chq_update: the number of experiments for 3p3h and 4hpf are 3 and 1
            target_pred = model_trace.nodes['target_pred']['value']
            target_true = model_trace.nodes['target_true']['value']
            # target_true = torch.mean(target_true.float(), dim=1).float()/(self.scale*3)
            target_true = torch.mean(target_true.float(), dim=1).float()/(self.scale*4)
            
            matrix_pred = model_trace.nodes['matrix_pred']['value']
            matrix_true = model_trace.nodes['matrix_true']['value']
            # matrix_true = torch.mean(matrix_true.float(), dim=1).float()/(self.scale*1)
            matrix_true = torch.mean(matrix_true.float(), dim=1).float()/(self.scale*2)

            target_rank_loss += self.lambda_rank(target_pred, target_true) / self.num_particles
            matrix_rank_loss += self.lambda_rank(matrix_pred, matrix_true) / self.num_particles

            # update_chq: add act_loss here with binary cross entropy criteria
            # act_pred = model_trace.nodes['act_pred']['value'].unsqueeze(1).float()
            # act_true = model_trace.nodes['act_label']['value'].float()
            # pred_act_loss += self.act_loss(act_pred, act_true)

            # # update_chq: consistency loss
            # norm_target_pred = (target_pred - target_pred.min()) / (target_pred.max() - target_pred.min())
            # norm_target_true = (target_true - target_true.min()) / (target_true.max() - target_true.min())

            # consistency_loss_pred = F.mse_loss(act_pred.float(), norm_target_pred)
            # consistency_loss_true = F.mse_loss(act_true.float(), norm_target_true)

            # consistency_diff = F.relu(consistency_loss_pred - consistency_loss_true) # +0.1

        loss = -elbo + (target_rank_loss + matrix_rank_loss) * self.lambda_w + (consistency_diff + pred_act_loss) * self.act_w
        warn_if_nan(loss, "loss")
        return loss

    def _differentiable_loss_particle(self, model_trace, guide_trace):
        elbo_particle = 0
        surrogate_elbo_particle = 0
        matrix_rank_loss = 0
        target_rank_loss = 0
        pred_act_loss = 0.0
        consistency_diff = 0.0
        log_r = None

        # Compute elbo and surrogate elbo
        for name, site in model_trace.nodes.items():
            if site["type"] == "sample":
                elbo_particle = elbo_particle + torch_item(site["log_prob_sum"])
                surrogate_elbo_particle = surrogate_elbo_particle + site["log_prob_sum"]

        for name, site in guide_trace.nodes.items():
            if site["type"] == "sample":
                log_prob, score_function_term, entropy_term = site["score_parts"]

                elbo_particle = elbo_particle - torch_item(site["log_prob_sum"])

                if not is_identically_zero(entropy_term):
                    surrogate_elbo_particle = surrogate_elbo_particle - entropy_term.sum()

                if not is_identically_zero(score_function_term):
                    if log_r is None:
                        log_r = pyro.infer.util._compute_log_r(model_trace, guide_trace)
                    site = log_r.sum_to(site["cond_indep_stack"])
                    surrogate_elbo_particle = surrogate_elbo_particle + (site * score_function_term).sum()

        # Compute LambdaRank loss
        # chq_update: the number of experiments for 3p3h and 4kp5 are 3 and 1
        matrix_pred = model_trace.nodes['matrix_pred']['value']
        matrix_true = model_trace.nodes['matrix_true']['value']
        # matrix_true = torch.mean(matrix_true.float(), dim=1).float()/(self.scale*3)
        matrix_true = torch.mean(matrix_true.float(), dim=1).float()/(self.scale*4)

        target_pred = model_trace.nodes['target_pred']['value']
        target_true = model_trace.nodes['target_true']['value']
        # target_true = torch.mean(target_true.float(), dim=1).float()/(self.scale*1)
        target_true = torch.mean(target_true.float(), dim=1).float()/(self.scale*2)

        target_rank_loss += self.lambda_rank(target_pred, target_true) / self.num_particles
        matrix_rank_loss += self.lambda_rank(matrix_pred, matrix_true) / self.num_particles

        # update_chq: add act_loss here with binary cross entropy criteria
        # act_pred = model_trace.nodes['act_pred']['value'].unsqueeze(1).float()
        # act_true = model_trace.nodes['act_label']['value'].float()
        # pred_act_loss = self.act_loss(act_pred, act_true)

        # # update_chq: consistency loss
        # norm_target_pred = (target_pred - target_pred.min()) / (target_pred.max() - target_pred.min())
        # norm_target_true = (target_true - target_true.min()) / (target_true.max() - target_true.min())

        # consistency_loss_pred = F.mse_loss(act_pred.float(), norm_target_pred)
        # consistency_loss_true = F.mse_loss(act_true.float(), norm_target_true)

        # consistency_diff = F.relu(consistency_loss_pred - consistency_loss_true) # +0.1

        elbo_ = -elbo_particle + (target_rank_loss + matrix_rank_loss) * self.lambda_w + (consistency_diff + pred_act_loss) * self.act_w
        surr_ = -surrogate_elbo_particle + (target_rank_loss + matrix_rank_loss) * self.lambda_w + (consistency_diff + pred_act_loss) * self.act_w

        return elbo_, surr_

    def differentiable_loss(self, model, guide, *args, **kwargs):
        """
        Computes the surrogate loss that can be differentiated with autograd
        to produce gradient estimates for the model and guide parameters
        """
        loss = 0.0
        surrogate_loss = 0.0
        for model_trace, guide_trace in self._get_traces(model, guide, args, kwargs):
            loss_particle, surrogate_loss_particle = self._differentiable_loss_particle(
                model_trace, guide_trace
            )
            surrogate_loss += surrogate_loss_particle / self.num_particles
            loss += loss_particle / self.num_particles
        warn_if_nan(surrogate_loss, "loss")
        return loss + (surrogate_loss - torch_item(surrogate_loss))

    def loss_and_grads(self, model, guide, *args, **kwargs):
        """
        :returns: returns an estimate of the ELBO combined with LambdaRank loss
        :rtype: float

        Computes the ELBO and LambdaRank loss, as well as the surrogate ELBO that is used to form the gradient estimator.
        Performs backward on the latter. Num_particle many samples are used to form the estimators.
        """
        loss = 0.0
        for model_trace, guide_trace in self._get_traces(model, guide, args, kwargs):
            loss_particle, surrogate_loss_particle = self._differentiable_loss_particle(
                model_trace, guide_trace
            )
            loss += loss_particle / self.num_particles

            trainable_params = any(
                site["type"] == "param"
                for trace in (model_trace, guide_trace)
                for site in trace.nodes.values()
            )

            if trainable_params and getattr(surrogate_loss_particle, "requires_grad", False):
                surrogate_loss_particle = surrogate_loss_particle / self.num_particles
                surrogate_loss_particle.backward(retain_graph=self.retain_graph)
        warn_if_nan(loss, "loss")
        return loss