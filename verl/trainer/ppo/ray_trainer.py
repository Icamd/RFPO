# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
FSDP PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import os
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum
from pprint import pprint
from typing import Type, Dict
from copy import deepcopy

import numpy as np
from codetiming import Timer
from omegaconf import OmegaConf, open_dict
from verl import DataProto
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.base import Worker
from verl.single_controller.ray import RayResourcePool, RayWorkerGroup, RayClassWithInitArgs
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.ppo import core_algos
from verl.utils.seqlen_balancing import get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path
from verl.utils.dataset.rl_dataset import RLHFDataset, collate_fn
from torch.utils.data import RandomSampler, SequentialSampler
from torchdata.stateful_dataloader import StatefulDataLoader
import re
import random
WorkerType = Type[Worker]
import math
from itertools import cycle

class Role(Enum):
    """
    To create more roles dynamically, you can subclass Role and add new members
    """
    Actor = 0
    Rollout = 1
    ActorRollout = 2
    Critic = 3
    RefPolicy = 4
    RewardModel = 5
    ActorRolloutRef = 6


class AdvantageEstimator(str, Enum):
    """
    Using an enumeration class to avoid spelling errors in adv_estimator
    """
    GAE = 'gae'
    GRPO = 'grpo'
    REINFORCE_PLUS_PLUS = 'reinforce_plus_plus'
    REMAX = 'remax'
    RLOO = 'rloo'


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    Mapping
    """
    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)

    def create_resource_pool(self):
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1 that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(process_on_nodes=process_on_nodes,
                                            use_gpu=True,
                                            max_colocate_count=1,
                                            name_prefix=resource_pool_name)
            self.resource_pool_dict[resource_pool_name] = resource_pool

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]


import torch
from verl.utils.torch_functional import masked_mean


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty='kl'):
    responses = data.batch['responses']
    response_length = responses.size(1)
    token_level_scores = data.batch['token_level_scores']
    batch_size = data.batch.batch_size[0]
    attention_mask = data.batch['attention_mask']
    response_mask = attention_mask[:, -response_length:]

    # compute kl between ref_policy and current policy
    if 'ref_log_prob' in data.batch.keys():
        kld = core_algos.kl_penalty(data.batch['old_log_probs'], data.batch['ref_log_prob'],
                                    kl_penalty=kl_penalty)  # (batch_size, response_length)
        kld = kld * response_mask
        beta = kl_ctrl.value
    else:
        beta = 0
        kld = torch.zeros_like(response_mask, dtype=torch.float32)

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch['token_level_rewards'] = token_level_rewards

    metrics = {'critic/kl': current_kl, 'critic/kl_coeff': beta}

    return data, metrics


def compute_advantage(data: DataProto, adv_estimator, gamma=1.0, lam=1.0, num_repeat=1):
    # prepare response group
    # TODO: add other ways to estimate advantages
    if adv_estimator == AdvantageEstimator.GAE:
        values = data.batch['values']
        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        response_mask = attention_mask[:, -response_length:]
        token_level_rewards = data.batch['token_level_rewards']
        advantages, returns = core_algos.compute_gae_advantage_return(token_level_rewards=token_level_rewards,
                                                                      values=values,
                                                                      eos_mask=response_mask,
                                                                      gamma=gamma,
                                                                      lam=lam)
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
    elif adv_estimator == AdvantageEstimator.GRPO:
        token_level_rewards = data.batch['token_level_rewards']
        index = data.non_tensor_batch['uid']
        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        response_mask = attention_mask[:, -response_length:]
        advantages, returns = core_algos.compute_grpo_outcome_advantage(token_level_rewards=token_level_rewards,
                                                                        eos_mask=response_mask,
                                                                        index=index)
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
    elif adv_estimator == AdvantageEstimator.REINFORCE_PLUS_PLUS:
        token_level_rewards = data.batch['token_level_rewards']
        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        response_mask = attention_mask[:, -response_length:]
        advantages, returns = core_algos.compute_reinforce_plus_plus_outcome_advantage(
            token_level_rewards=token_level_rewards, eos_mask=response_mask, gamma=gamma)
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
    elif adv_estimator == AdvantageEstimator.REMAX:
        token_level_rewards = data.batch['token_level_rewards']
        index = data.non_tensor_batch['uid']
        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        response_mask = attention_mask[:, -response_length:]

        reward_baselines = data.batch['reward_baselines']

        advantages, returns = core_algos.compute_remax_outcome_advantage(token_level_rewards=token_level_rewards,
                                                                         reward_baselines=reward_baselines,
                                                                         eos_mask=response_mask)

        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
    elif adv_estimator == AdvantageEstimator.RLOO:
        token_level_rewards = data.batch['token_level_rewards']
        index = data.non_tensor_batch['uid']
        responses = data.batch['responses']
        response_length = responses.size(-1)
        attention_mask = data.batch['attention_mask']
        response_mask = attention_mask[:, -response_length:]
        advantages, returns = core_algos.compute_rloo_outcome_advantage(token_level_rewards=token_level_rewards,
                                                                        eos_mask=response_mask,
                                                                        index=index)
        data.batch['advantages'] = advantages
        data.batch['returns'] = returns
    else:
        raise NotImplementedError
    return data


def reduce_metrics(metrics: dict):
    for key, val in metrics.items():
        metrics[key] = np.mean(val)
    return metrics


def _compute_response_info(batch):
    response_length = batch.batch['responses'].shape[-1]

    prompt_mask = batch.batch['attention_mask'][:, :-response_length]
    response_mask = batch.batch['attention_mask'][:, -response_length:]

    prompt_length = prompt_mask.sum(-1).float()
    response_length = response_mask.sum(-1).float()  # (batch_size,)

    return dict(
        response_mask=response_mask,
        prompt_length=prompt_length,
        response_length=response_length,
    )


def compute_data_metrics(batch, use_critic=True):
    # TODO: add response length
    sequence_score = batch.batch['token_level_scores'].sum(-1)
    sequence_reward = batch.batch['token_level_rewards'].sum(-1)

    advantages = batch.batch['advantages']
    returns = batch.batch['returns']

    max_response_length = batch.batch['responses'].shape[-1]

    prompt_mask = batch.batch['attention_mask'][:, :-max_response_length].bool()
    response_mask = batch.batch['attention_mask'][:, -max_response_length:].bool()

    max_prompt_length = prompt_mask.size(-1)

    response_info = _compute_response_info(batch)
    prompt_length = response_info['prompt_length']
    response_length = response_info['response_length']

    valid_adv = torch.masked_select(advantages, response_mask)
    valid_returns = torch.masked_select(returns, response_mask)

    if use_critic:
        values = batch.batch['values']
        valid_values = torch.masked_select(values, response_mask)
        return_diff_var = torch.var(valid_returns - valid_values)
        return_var = torch.var(valid_returns)

    metrics = {
        # score
        'critic/score/mean':
            torch.mean(sequence_score).detach().item(),
        'critic/score/max':
            torch.max(sequence_score).detach().item(),
        'critic/score/min':
            torch.min(sequence_score).detach().item(),
        # reward
        'critic/rewards/mean':
            torch.mean(sequence_reward).detach().item(),
        'critic/rewards/max':
            torch.max(sequence_reward).detach().item(),
        'critic/rewards/min':
            torch.min(sequence_reward).detach().item(),
        # adv
        'critic/advantages/mean':
            torch.mean(valid_adv).detach().item(),
        'critic/advantages/max':
            torch.max(valid_adv).detach().item(),
        'critic/advantages/min':
            torch.min(valid_adv).detach().item(),
        # returns
        'critic/returns/mean':
            torch.mean(valid_returns).detach().item(),
        'critic/returns/max':
            torch.max(valid_returns).detach().item(),
        'critic/returns/min':
            torch.min(valid_returns).detach().item(),
        **({
            # values
            'critic/values/mean': torch.mean(valid_values).detach().item(),
            'critic/values/max': torch.max(valid_values).detach().item(),
            'critic/values/min': torch.min(valid_values).detach().item(),
            # vf explained var
            'critic/vf_explained_var': (1.0 - return_diff_var / (return_var + 1e-5)).detach().item(),
        } if use_critic else {}),

        # response length
        'response_length/mean':
            torch.mean(response_length).detach().item(),
        'response_length/max':
            torch.max(response_length).detach().item(),
        'response_length/min':
            torch.min(response_length).detach().item(),
        'response_length/clip_ratio':
            torch.mean(torch.eq(response_length, max_response_length).float()).detach().item(),
        # prompt length
        'prompt_length/mean':
            torch.mean(prompt_length).detach().item(),
        'prompt_length/max':
            torch.max(prompt_length).detach().item(),
        'prompt_length/min':
            torch.min(prompt_length).detach().item(),
        'prompt_length/clip_ratio':
            torch.mean(torch.eq(prompt_length, max_prompt_length).float()).detach().item(),
    }
    return metrics


def compute_timing_metrics(batch, timing_raw):
    response_info = _compute_response_info(batch)
    num_prompt_tokens = torch.sum(response_info['prompt_length']).item()
    num_response_tokens = torch.sum(response_info['response_length']).item()
    num_overall_tokens = num_prompt_tokens + num_response_tokens

    num_tokens_of_section = {
        'gen': num_response_tokens,
        **{
            name: num_overall_tokens for name in ['ref', 'values', 'adv', 'update_critic', 'update_actor']
        },
    }

    return {
        **{
            f'timing_s/{name}': value for name, value in timing_raw.items()
        },
        **{
            f'timing_per_token_ms/{name}': timing_raw[name] * 1000 / num_tokens_of_section[name] for name in set(num_tokens_of_section.keys(
            )) & set(timing_raw.keys())
        },
    }


@contextmanager
def _timer(name: str, timing_raw: Dict[str, float]):
    with Timer(name=name, logger=None) as timer:
        yield
    timing_raw[name] = timer.last


class RayPPOTrainer(object):
    """
    Note that this trainer runs on the driver process on a single CPU/GPU node.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(self,
                 config,
                 tokenizer,
                 role_worker_mapping: dict[Role, WorkerType],
                 resource_pool_manager: ResourcePoolManager,
                 ray_worker_group_cls: RayWorkerGroup = RayWorkerGroup,
                 processor=None,
                 reward_fn=None,
                 val_reward_fn=None):

        # assert torch.cuda.is_available(), 'cuda must be available on driver'

        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn

        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, 'Currently, only support hybrid engine'

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f'{role_worker_mapping.keys()=}'

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = Role.RefPolicy in role_worker_mapping
        self.use_rm = Role.RewardModel in role_worker_mapping
        self.ray_worker_group_cls = ray_worker_group_cls

        # define KL control
        if self.use_reference_policy:
            if config.algorithm.kl_ctrl.type == 'fixed':
                self.kl_ctrl = core_algos.FixedKLController(kl_coef=config.algorithm.kl_ctrl.kl_coef)
            elif config.algorithm.kl_ctrl.type == 'adaptive':
                assert config.algorithm.kl_ctrl.horizon > 0, f'horizon must be larger than 0. Got {config.critic.kl_ctrl.horizon}'
                self.kl_ctrl = core_algos.AdaptiveKLController(init_kl_coef=config.algorithm.kl_ctrl.kl_coef,
                                                               target_kl=config.algorithm.kl_ctrl.target_kl,
                                                               horizon=config.algorithm.kl_ctrl.horizon)
            else:
                raise NotImplementedError
        else:
            self.kl_ctrl = core_algos.FixedKLController(kl_coef=0.)

        if self.config.algorithm.adv_estimator == AdvantageEstimator.GAE:
            self.use_critic = True
        elif self.config.algorithm.adv_estimator in [
                AdvantageEstimator.GRPO, AdvantageEstimator.REINFORCE_PLUS_PLUS, AdvantageEstimator.REMAX,
                AdvantageEstimator.RLOO
        ]:
            self.use_critic = False
        else:
            raise NotImplementedError

        self._validate_config()
        self._create_dataloader()

    def _validate_config(self):
        config = self.config
        # number of GPUs total
        n_gpus = config.trainer.n_gpus_per_node * config.trainer.nnodes

        # 1. Check total batch size for data correctness
        real_train_batch_size = config.data.train_batch_size * config.actor_rollout_ref.rollout.n
        assert real_train_batch_size % n_gpus == 0, \
            f"real_train_batch_size ({real_train_batch_size}) must be divisible by total n_gpus ({n_gpus})."

        # A helper function to check "micro_batch_size" vs "micro_batch_size_per_gpu"
        # We throw an error if the user sets both. The new convention is "..._micro_batch_size_per_gpu".
        def check_mutually_exclusive(mbs, mbs_per_gpu, name: str):
            if mbs is None and mbs_per_gpu is None:
                raise ValueError(f"[{name}] Please set at least one of '{name}.micro_batch_size' or "
                                 f"'{name}.micro_batch_size_per_gpu'.")

            if mbs is not None and mbs_per_gpu is not None:
                raise ValueError(f"[{name}] You have set both '{name}.micro_batch_size' AND "
                                 f"'{name}.micro_batch_size_per_gpu'. Please remove '{name}.micro_batch_size' "
                                 f"because only '*_micro_batch_size_per_gpu' is supported (the former is deprecated).")

        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            # actor: ppo_micro_batch_size vs. ppo_micro_batch_size_per_gpu
            check_mutually_exclusive(config.actor_rollout_ref.actor.ppo_micro_batch_size,
                                     config.actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu,
                                     "actor_rollout_ref.actor")

            # reference: log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(config.actor_rollout_ref.ref.log_prob_micro_batch_size,
                                     config.actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu,
                                     "actor_rollout_ref.ref")

            #  The rollout section also has log_prob_micro_batch_size vs. log_prob_micro_batch_size_per_gpu
            check_mutually_exclusive(config.actor_rollout_ref.rollout.log_prob_micro_batch_size,
                                     config.actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu,
                                     "actor_rollout_ref.rollout")

        if self.use_critic and not config.critic.use_dynamic_bsz:
            # Check for critic micro-batch size conflicts
            check_mutually_exclusive(config.critic.ppo_micro_batch_size, config.critic.ppo_micro_batch_size_per_gpu,
                                     "critic")

        # Check for reward model micro-batch size conflicts
        if config.reward_model.enable and not config.reward_model.use_dynamic_bsz:
            check_mutually_exclusive(config.reward_model.micro_batch_size, config.reward_model.micro_batch_size_per_gpu,
                                     "reward_model")

        # Actor
        # if NOT dynamic_bsz, we must ensure:
        #    ppo_mini_batch_size is divisible by ppo_micro_batch_size
        #    ppo_micro_batch_size * sequence_parallel_size >= n_gpus
        if not config.actor_rollout_ref.actor.use_dynamic_bsz:
            sp_size = config.actor_rollout_ref.actor.get('ulysses_sequence_parallel_size', 1)
            if config.actor_rollout_ref.actor.ppo_micro_batch_size is not None:
                assert config.actor_rollout_ref.actor.ppo_mini_batch_size % config.actor_rollout_ref.actor.ppo_micro_batch_size == 0
                assert config.actor_rollout_ref.actor.ppo_micro_batch_size * sp_size >= n_gpus

        # critic
        if self.use_critic and not config.critic.use_dynamic_bsz:
            sp_size = config.critic.get('ulysses_sequence_parallel_size', 1)
            if config.critic.ppo_micro_batch_size is not None:
                assert config.critic.ppo_mini_batch_size % config.critic.ppo_micro_batch_size == 0
                assert config.critic.ppo_micro_batch_size * sp_size >= n_gpus

        # Check if use_remove_padding is enabled when using sequence parallelism for fsdp
        if config.actor_rollout_ref.actor.strategy == 'fsdp':
            if config.actor_rollout_ref.actor.get('ulysses_sequence_parallel_size', 1) > 1 or \
                    config.actor_rollout_ref.ref.get('ulysses_sequence_parallel_size', 1) > 1:
                assert config.actor_rollout_ref.model.use_remove_padding, \
                    "When using sequence parallelism for actor/ref policy, you must enable `use_remove_padding`."

        if self.use_critic and config.critic.strategy == 'fsdp':
            if config.critic.get('ulysses_sequence_parallel_size', 1) > 1:
                assert config.critic.model.use_remove_padding, \
                    "When using sequence parallelism for critic, you must enable `use_remove_padding`."

        if config.data.get('val_batch_size', None) is not None:
            print(
                f"WARNING: val_batch_size is deprecated. Validation datasets are sent to inference engines as a whole batch, which will schedule the memory themselves."
            )

        print("[validate_config] All configuration checks passed successfully!")

    def _create_dataloader(self):
        # TODO: we have to make sure the batch size is divisible by the dp size
        self.train_dataset = RLHFDataset(parquet_files=self.config.data.train_files,
                                         tokenizer=self.tokenizer,
                                         processor=self.processor,
                                         prompt_key=self.config.data.prompt_key,
                                         image_key=self.config.data.get('image_key', 'images'),
                                         max_prompt_length=self.config.data.max_prompt_length,
                                         filter_prompts=True,
                                         return_raw_chat=self.config.data.get('return_raw_chat', False),
                                         truncation='error')
        # use sampler for better ckpt resume
        if self.config.data.shuffle:
            train_dataloader_generator = torch.Generator()
            train_dataloader_generator.manual_seed(self.config.data.get('seed', 1))
            sampler = RandomSampler(data_source=self.train_dataset, generator=train_dataloader_generator)
        else:
            sampler = SequentialSampler(data_source=self.train_dataset)

        self.train_dataloader = StatefulDataLoader(dataset=self.train_dataset,
                                                   batch_size=self.config.data.train_batch_size,
                                                   num_workers=8,
                                                   drop_last=True,
                                                   collate_fn=collate_fn,
                                                   sampler=sampler)

        self.val_dataset = RLHFDataset(parquet_files=self.config.data.val_files,
                                       tokenizer=self.tokenizer,
                                       processor=self.processor,
                                       prompt_key=self.config.data.prompt_key,
                                       image_key=self.config.data.get('image_key', 'images'),
                                       max_prompt_length=self.config.data.max_prompt_length,
                                       filter_prompts=True,
                                       return_raw_chat=self.config.data.get('return_raw_chat', False),
                                       truncation='error')
        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            # Validation datasets are sent to inference engines as a whole batch,
            # which will schedule the memory themselves.
            batch_size=len(self.val_dataset),
            num_workers=8,
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn)

        assert len(self.train_dataloader) >= 1
        assert len(
            self.val_dataloader
        ) == 1, "Validation dataloader must have a single batch, which inference engines will schedule the memory themselves."

        print(f'Size of train dataloader: {len(self.train_dataloader)}')

        # inject total_training_steps to actor/critic optim_config. This is hacky.
        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f'Total training steps: {self.total_training_steps}')

        OmegaConf.set_struct(self.config, True)
        with open_dict(self.config):
            self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
            self.config.critic.optim.total_training_steps = total_training_steps

    def _maybe_log_val_generations_to_wandb(self, inputs, outputs, scores):
        """Log a table of validation samples to wandb"""

        generations_to_log = self.config.trainer.val_generations_to_log_to_wandb

        if generations_to_log == 0:
            return

        if generations_to_log > 0 and 'wandb' not in self.config.trainer.logger:
            print(
                'WARNING: `val_generations_to_log_to_wandb` is set to a positive value, but no wandb logger is found. ')
            return

        import wandb
        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Create column names for all samples
        columns = ["step"] + sum([[f"input_{i+1}", f"output_{i+1}", f"score_{i+1}"] for i in range(len(samples))], [])

        if not hasattr(self, 'validation_table'):
            # Initialize the table on first call
            self.validation_table = wandb.Table(columns=columns)

        new_table = wandb.Table(columns=columns, data=self.validation_table.data)

        # Add new row with all data
        row_data = []
        row_data.append(self.global_steps)
        for sample in samples:
            row_data.extend(sample)

        new_table.add_data(*row_data)

        # Update reference and log
        wandb.log({"val/generations": new_table}, step=self.global_steps)
        self.validation_table = new_table

    def _validate(self):
        reward_tensor_lst = []
        data_source_lst = []

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_scores = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch['reward_model']['style'] == 'model':
                return {}

            # Store original inputs
            input_ids = test_batch.batch['input_ids']
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)

            if 'multi_modal_inputs' in test_batch.non_tensor_batch.keys():
                test_gen_batch = test_batch.pop(
                    batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                    non_tensor_batch_keys=['raw_prompt_ids', 'multi_modal_data', 'multi_modal_inputs'],
                )
            else:
                test_gen_batch = test_batch.pop(
                    batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                    non_tensor_batch_keys=['raw_prompt_ids'],
                )

            test_gen_batch.meta_info = {
                'eos_token_id': self.tokenizer.eos_token_id,
                'pad_token_id': self.tokenizer.pad_token_id,
                'recompute_log_prob': False,
                'do_sample': False,
                'validate': True,
            }

            # pad to be divisible by dp_size
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, self.actor_rollout_wg.world_size)
            test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)#调用GPU
            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)
            print('validation generation end')

            # Store generated outputs
            output_ids = test_output_gen_batch.batch['responses']
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)

            # evaluate using reward_function
            reward_tensor = self.val_reward_fn(test_batch)

            # Store scores
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_tensor_lst.append(reward_tensor)
            data_source_lst.append(test_batch.non_tensor_batch.get('data_source', ['unknown'] * reward_tensor.shape[0]))

        self._maybe_log_val_generations_to_wandb(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        reward_tensor = torch.cat(reward_tensor_lst, dim=0).sum(-1).cpu()  # (batch_size,)
        data_sources = np.concatenate(data_source_lst, axis=0)

        # evaluate test_score based on data source
        data_source_reward = {}
        for i in range(reward_tensor.shape[0]):
            data_source = data_sources[i]
            if data_source not in data_source_reward:
                data_source_reward[data_source] = []
            data_source_reward[data_source].append(reward_tensor[i].item())

        metric_dict = {}
        for data_source, rewards in data_source_reward.items():
            metric_dict[f'val/test_score/{data_source}'] = np.mean(rewards)

        return metric_dict

    def init_workers(self):
        """Init resource pool and worker group"""
        #breakpoint()
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.ActorRollout],
                                                     config=self.config.actor_rollout_ref,
                                                     role='actor_rollout')
            self.resource_pool_to_cls[resource_pool]['actor_rollout'] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=self.config.critic)
            self.resource_pool_to_cls[resource_pool]['critic'] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RefPolicy],
                                                  config=self.config.actor_rollout_ref,
                                                  role='ref')
            self.resource_pool_to_cls[resource_pool]['ref'] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool]['rm'] = rm_cls


        all_wg = {}
        self.wg_dicts = []
        for resource_pool, class_dict in self.resource_pool_to_cls.items():
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(resource_pool=resource_pool, ray_cls_with_init=worker_dict_cls)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

            self.wg_dicts.append(wg_dict)

        if self.use_critic:
            self.critic_wg = all_wg['critic']
            self.critic_wg.init_model()

        if self.use_reference_policy:
            self.ref_policy_wg = all_wg['ref']
            self.ref_policy_wg.init_model()

        if self.use_rm:
            self.rm_wg = all_wg['rm']
            self.rm_wg.init_model()
        #breakpoint()
        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg['actor_rollout']
        self.actor_rollout_wg.init_model()

    def _save_checkpoint(self):
        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(self.config.trainer.default_local_dir,
                                                f'global_step_{self.global_steps}')
        actor_local_path = os.path.join(local_global_step_folder, 'actor')

        actor_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(
            self.config.trainer.default_hdfs_dir, f'global_step_{self.global_steps}', 'actor')
        self.actor_rollout_wg.save_checkpoint(actor_local_path,
                                              actor_remote_path,
                                              self.global_steps,
                                              remove_previous_ckpt=self.config.trainer.remove_previous_ckpt_in_save)

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, 'critic')
            critic_remote_path = None if self.config.trainer.default_hdfs_dir is None else os.path.join(
                self.config.trainer.default_hdfs_dir, f'global_step_{self.global_steps}', 'critic')
            self.critic_wg.save_checkpoint(critic_local_path,
                                           critic_remote_path,
                                           self.global_steps,
                                           remove_previous_ckpt=self.config.trainer.remove_previous_ckpt_in_save)

        # save dataloader
        dataloader_local_path = os.path.join(local_global_step_folder, 'data.pt')
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(self.config.trainer.default_local_dir,
                                                           'latest_checkpointed_iteration.txt')
        with open(local_latest_checkpointed_iteration, 'w') as f:
            f.write(str(self.global_steps))

    def _load_checkpoint(self):
        if self.config.trainer.resume_mode == 'disable':
            return 0

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            NotImplementedError('load from hdfs is not implemented yet')
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == 'auto':
            if global_step_folder is None:
                print('Training from scratch')
                return 0
        else:
            if not (self.config.trainer.resume_from_path and global_step_folder is not None):
                assert isinstance(self.config.trainer.resume_mode, str), "resume ckpt must be str type"
                assert 'global_step_' in self.config.trainer.resume_mode, "resume ckpt must specify the global_steps"
                global_step_folder = self.config.trainer.resume_mode
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f'Load from checkpoint folder: {global_step_folder}')
        # set global step
        self.global_steps = int(global_step_folder.split('global_step_')[-1])

        print(f'Setting global step to {self.global_steps}')
        print(f'Resuming from {global_step_folder}')

        actor_path = os.path.join(global_step_folder, 'actor')
        critic_path = os.path.join(global_step_folder, 'critic')
        # load actor
        self.actor_rollout_wg.load_checkpoint(actor_path,
                                              del_local_after_load=self.config.trainer.del_local_ckpt_after_load)
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(critic_path,
                                           del_local_after_load=self.config.trainer.del_local_ckpt_after_load)

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, 'data.pt')
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix='global_seqlen'):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch['attention_mask']
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch['attention_mask'].view(batch_size, -1).sum(-1).tolist()  # (train_batch_size, input_len + output_len)
        world_size = self.actor_rollout_wg.world_size
        global_partition_lst = get_seqlen_balanced_partitions(global_seqlen_lst,
                                                              k_partitions=world_size,
                                                              equal_size=True)
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(seqlen_list=global_seqlen_lst,
                                                    partitions=global_partition_lst,
                                                    prefix=logging_prefix)
        metrics.update(global_balance_stats)

    def create_judge_prompt(self, batch, answer_reward_strict):
        answer_reward = torch.sum(self.reward_fn(batch), dim=1)
        batch_dict_judge = {}
        input_ids_list = []
        attention_mask_list = []
        position_ids_list = []
        reward_model_list = []
        raw_prompt_ids_list = []
        data_source_list = []
        index_list = []
        ability_list = []
        zeros_positions = torch.nonzero(answer_reward_strict == 0, as_tuple=True)[0].tolist()
        ones_positions = torch.nonzero(answer_reward == 1, as_tuple=True)[0].tolist()
        s_list = []
        true_or_false = []

        for i in range(self.config.data.train_batch_size):
            if i % 2 == 0:
                s = random.choice(zeros_positions)
            else:
                s = random.choice(ones_positions)
            s_list.append(s)
            input_text = self.tokenizer.decode(batch.batch['prompts'][s][-batch.batch['attention_mask'][s][:self.config.data.max_prompt_length].sum():])
            response_text = self.tokenizer.decode(batch.batch['responses'][s][:batch.batch['attention_mask'][s][-self.config.data.max_response_length:].sum()])
            ###
            judge_prompt = 'Given a question and its reasoning process, think step by step and verify whether the reasoning process and the final answer is correct:'# If the answer is correct, the final judgment is True. Otherwise, it should be False.'# The verification should consider two aspects:\n1. Whether the answer correctly addresses the question.\n2. Whether the answer follows the required format of the question.\nIf the answer is correct in both aspects, the final judgment should be True. Otherwise, it should be False.'
            start_marker = "<|im_start|>user"
            index = input_text.find(start_marker)
            judge_input_text = input_text[:index + len(start_marker)] + "\n" + judge_prompt + '\n\n**Question:**' + input_text[index + len(start_marker):-33] + '\n\n**Reasoning Process and Answer:**\n' + response_text + '\nLet\'s examine the reasoning chain step by step to verify whether the reasoning process and the answer are "True" or "False", and place the following two items respectively after two separate "####" at the end of your output:\n 1. Your final judgment on the correctness of the reasoning process and the answer, and \n2. The final answer (original answer if it is True, or corrected answer if the original answer is False).' +'\n<|im_start|>assistant\n'
            #judge_input_text = input_text + response_text[:50]
            judge_input_ids = self.tokenizer.encode(judge_input_text)
            ###
            raw_prompt_ids_list.append(judge_input_ids)
            prompt_len = len(judge_input_ids)
            input_ids_list.append([151643]*max((self.config.data.max_prompt_length - prompt_len), 0) + judge_input_ids)
            attention_mask_list.append([0]*max(self.config.data.max_prompt_length - prompt_len, 0) + [1]*len(judge_input_ids))
            position_ids_list.append([0] * max(self.config.data.max_prompt_length - prompt_len, 0) + list(range(0, len(judge_input_ids))))

            new_entry = batch.non_tensor_batch['reward_model'][s].copy()
            if i % 2 == 0:
                true_or_false.extend(['False']*self.config.actor_rollout_ref.rollout.n)
            else:
                true_or_false.extend(['True']*self.config.actor_rollout_ref.rollout.n)
            reward_model_list.append(new_entry)

            data_source_list.append(batch.non_tensor_batch['data_source'][s])
            index_list.append(batch.non_tensor_batch['index'][s])
            ability_list.append(batch.non_tensor_batch['ability'][s])


        batch_dict_judge['input_ids'] = torch.tensor(input_ids_list)
        batch_dict_judge['attention_mask'] = torch.tensor(attention_mask_list)
        batch_dict_judge['position_ids'] = torch.tensor(position_ids_list)
        arr = np.empty(len(raw_prompt_ids_list), dtype=object)
        arr[:] = raw_prompt_ids_list
        batch_dict_judge['raw_prompt_ids'] = arr
        # batch_dict_judge['raw_prompt_ids'] = np.array(raw_prompt_ids_list, dtype=object)
        batch_dict_judge['data_source'] = np.array(data_source_list, dtype=object)
        batch_dict_judge['index'] = np.array(index_list, dtype=object)
        #batch_dict_judge['extra_info'] = batch.non_tensor_batch['extra_info'].copy()
        batch_dict_judge['reward_model'] = np.array(reward_model_list, dtype=object)
        batch_dict_judge['ability'] = np.array(ability_list, dtype=object)


        batch_judge: DataProto = DataProto.from_single_dict(batch_dict_judge)

        return batch_judge, s_list, true_or_false


    def create_locate_prompt(self, batch, answer_reward_strict):
        batch_dict_locate = {}
        input_ids_list = []
        attention_mask_list = []
        position_ids_list = []
        reward_model_list = []
        raw_prompt_ids_list = []
        data_source_list = []
        index_list = []
        ability_list = []
        sample_match_loop = []
        sample_match = []
        answer_reward_2d = answer_reward_strict.view(self.config.data.train_batch_size, self.config.actor_rollout_ref.rollout.n)
        num_errors = self.config.actor_rollout_ref.rollout.n - answer_reward_2d.sum(dim=1)
        values, indices = torch.sort(num_errors, descending=True) 
        non_zero_indices = indices[values != 0]
        non_zero_samples_list = non_zero_indices.tolist()

        correct_samples = (num_errors == 0).nonzero().squeeze(dim=1).tolist()
        for i in range(self.config.data.train_batch_size):
            current_sample = i
            current_replacement = 0
            if i in correct_samples:
                current_sample = non_zero_samples_list[current_replacement]
                current_replacement += 1
                if current_replacement >= len(non_zero_samples_list):
                    current_replacement = 0
            j = random.choice((answer_reward_2d[current_sample] == 0).nonzero(as_tuple=True)[0].tolist())  

            sample_match_loop.append(current_sample*self.config.actor_rollout_ref.rollout.n + j)
            sample_match.extend([current_sample*self.config.actor_rollout_ref.rollout.n + j] * self.config.actor_rollout_ref.rollout.n)

        for i in sample_match_loop:
            input_text = self.tokenizer.decode(batch.batch['prompts'][i][-batch.batch['attention_mask'][i][:self.config.data.max_prompt_length].sum():])
            response_text = self.tokenizer.decode(batch.batch['responses'][i][:batch.batch['attention_mask'][i][-self.config.data.max_response_length:].sum()])
            ###
            locate_prompt = 'You are given a question and an **incorrect answer** with its reasoning process:'
            start_marker = "<|im_start|>user"
            index = input_text.find(start_marker)
            locate_input_text = input_text[:index + len(start_marker)] + "\n" + locate_prompt + '\n\n**Question:**' + input_text[index + len(start_marker):-33] + '\n\n**Incorrect Answer:**\n' + response_text + '\n\nPlease analyze the provided reasoning chain step by step to identify the root cause of the error in the answer, then point out the exact sentence where the reasoning process first went wrong. Please ensure that the reasoning chain is correct up to that sentence, but continuing from that sentence leads directly to the incorrect final answer. Please place "#### Incorrect reasoning sentence: error sentence (from original reasoning process)" at **the end** of your output.' +'\n<|im_start|>assistant\n'
            locate_input_ids = self.tokenizer.encode(locate_input_text)
            ###
            raw_prompt_ids_list.append(locate_input_ids)
            prompt_len = len(locate_input_ids)
            input_ids_list.append([151643]*max(self.config.data.max_prompt_length - prompt_len, 0) + locate_input_ids)
            attention_mask_list.append([0]*max(self.config.data.max_prompt_length - prompt_len, 0) + [1]*len(locate_input_ids))
            position_ids_list.append([0] * max(self.config.data.max_prompt_length - prompt_len, 0) + list(range(0, len(locate_input_ids))))
            ###
            new_entry = batch.non_tensor_batch['reward_model'][i].copy()
            # is_correct = bool(answer_reward_strict[i].item()
            # new_entry['ground_truth'] = is_correct
            reward_model_list.append(new_entry)
            ###
            data_source_list.append(batch.non_tensor_batch['data_source'][i])
            index_list.append(batch.non_tensor_batch['index'][i])
            ability_list.append(batch.non_tensor_batch['ability'][i])


        batch_dict_locate['input_ids'] = torch.tensor(input_ids_list)
        batch_dict_locate['attention_mask'] = torch.tensor(attention_mask_list)
        batch_dict_locate['position_ids'] = torch.tensor(position_ids_list)
        arr = np.empty(len(raw_prompt_ids_list), dtype=object)
        arr[:] = raw_prompt_ids_list
        batch_dict_locate['raw_prompt_ids'] = arr
        batch_dict_locate['data_source'] = np.array(data_source_list, dtype=object)
        batch_dict_locate['index'] = np.array(index_list, dtype=object)
        #batch_dict_locate['extra_info'] = batch.non_tensor_batch['extra_info'].copy()
        batch_dict_locate['reward_model'] = np.array(reward_model_list, dtype=object)
        batch_dict_locate['ability'] = np.array(ability_list, dtype=object)

        ###
        batch_locate: DataProto = DataProto.from_single_dict(batch_dict_locate)

        return batch_locate, sample_match, sample_match_loop


    def find_common_occurrences(self, list1, list2, long_str):
        # 
        common = set(list1) & set(list2)
        if not common:
            return None  # 
        # 
        all_occurrences = []
        for substr in common:
            start = 0
            while True:
                idx = long_str.find(substr, start)
                if idx == -1:
                    break
                end = idx + len(substr)
                all_occurrences.append((idx, end))
                start = idx + 1

        if not all_occurrences:
            return None  # 

        # 
        min_start = min(occ[0] for occ in all_occurrences)
        max_end_sub = max(occ[1] for occ in all_occurrences)
        max_end = max_end_sub - 1  # 

        # 
        sentences = []
        pattern = r'[^.?!;:,]*[.?!;:,]|.+'
        for match in re.finditer(pattern, long_str):
            start = match.start()
            end = match.end()
            sentences.append((start, end - 1))  # 

        if not sentences:
            return None

        # 
        first_sentence = None
        for s, e in sentences:
            if s <= min_start <= e:
                first_sentence = (s, e)
                break

        # 
        last_sentence = None
        for s, e in sentences:
            if s <= max_end <= e:
                last_sentence = (s, e)
        # 
        if not last_sentence:
            last_sentence = sentences[-1]
        if not first_sentence or not last_sentence:
            return None

        # 
        return (first_sentence[0], last_sentence[1])


    def seperate_sentence(self, text):
        text = text.replace("<|im_end|>", "")
        # 
        paragraphs = text.split("\n")
        # 
        sentences = []
        # 
        for paragraph in paragraphs:
            # 
            paragraph_sentences = re.split(r'[.!?:"#;]\s*', paragraph.strip())
            sentences.extend(paragraph_sentences)
        # 
        sentences = [sentence for sentence in sentences if sentence.strip() and len(sentence.strip()) > 6]

        return sentences


    def count_sentences_for_reward_coef(self, text, start_pos, end_pos):
        # 
        substring = text[start_pos:end_pos]
        # 
        sentences = substring.split('.')
        # 
        sentence_count = len(sentences)

        return sentence_count


    def create_regen_prompt(self, batch, batch_locate, sample_match):
        #
        batch_dict_regen = {}
        input_ids_list = []
        attention_mask_list = []
        position_ids_list = []
        reward_model_list = []
        raw_prompt_ids_list = []
        data_source_list = []
        index_list = []
        ability_list = []
        reward_coef = []
        break_point_list = []

        batch_dict_regen_orig = {}
        orig_input_ids_list = []
        orig_attention_mask_list = []
        orig_position_ids_list = []
        orig_raw_prompt_ids_list = []
        orig_data_source_list = []
        orig_index_list = []
        orig_reward_model_list = []
        orig_ability_list = []

        j = 0###

        for i in sample_match:
            input_text = self.tokenizer.decode(batch.batch['prompts'][i][-batch.batch['attention_mask'][i][:self.config.data.max_prompt_length].sum():])
            response_text = self.tokenizer.decode(batch.batch['responses'][i][:batch.batch['attention_mask'][i][-self.config.data.max_response_length:].sum()])
            locate_response_text = self.tokenizer.decode(batch_locate.batch['responses'][j][:batch_locate.batch['attention_mask'][j][-self.config.data.max_response_length:].sum()])
            break_point_1 = 0 ###
            break_point_2 = 0 ###
            ###
            start_pos = locate_response_text.rfind("Incorrect reasoning sentence")
            if start_pos == -1:
                reward_coef.append(0)
            else:
                start_pos += 28
                end_pos = locate_response_text.find("####", start_pos)
                if end_pos == -1:
                    end_pos = len(locate_response_text)
                extracted_text = locate_response_text[start_pos:end_pos].strip()
                error_sentence = self.seperate_sentence(extracted_text)
                sentences = self.seperate_sentence(response_text)
                location_range = self.find_common_occurrences(error_sentence, sentences, response_text)
                if location_range == None:
                    reward_coef.append(0)
                else:
                    break_point_1 = location_range[0]###
                    break_point_2 = location_range[1]###
                    sentence_num = self.count_sentences_for_reward_coef(response_text, break_point_1, break_point_2)
                    reward_coef.append(1/sentence_num*sentence_num)

            break_point_list.append(break_point_1)

            regen_input_text = input_text + response_text[:break_point_1]
            regen_orig_input_text = input_text + response_text[:break_point_2]
            regen_input_ids = self.tokenizer.encode(regen_input_text)
            regen_orig_input_ids = self.tokenizer.encode(regen_orig_input_text)

            ### 
            raw_prompt_ids_list.append(regen_input_ids)
            prompt_len = len(regen_input_ids)
            input_ids_list.append([151643]*max((self.config.data.max_prompt_length - prompt_len), 0) + regen_input_ids)
            attention_mask_list.append([0]*max(self.config.data.max_prompt_length - prompt_len, 0) + [1]*len(regen_input_ids))
            position_ids_list.append([0] * max(self.config.data.max_prompt_length - prompt_len, 0) + list(range(0, len(regen_input_ids))))
            ### 
            new_entry = batch.non_tensor_batch['reward_model'][i].copy()
            reward_model_list.append(new_entry)
            ### 
            data_source_list.append(batch.non_tensor_batch['data_source'][i])
            index_list.append(batch.non_tensor_batch['index'][i])
            ability_list.append(batch.non_tensor_batch['ability'][i])

            ### 
            orig_raw_prompt_ids_list.append(regen_orig_input_ids)
            orig_prompt_len = len(regen_orig_input_ids)
            orig_input_ids_list.append([151643]*max((self.config.data.max_prompt_length - orig_prompt_len), 0) + regen_orig_input_ids)
            orig_attention_mask_list.append([0]*max(self.config.data.max_prompt_length - orig_prompt_len, 0) + [1]*len(regen_orig_input_ids))
            orig_position_ids_list.append([0] * max(self.config.data.max_prompt_length - orig_prompt_len, 0) + list(range(0, len(regen_orig_input_ids))))
            ###
            orig_new_entry = batch.non_tensor_batch['reward_model'][i].copy()
            orig_reward_model_list.append(orig_new_entry)
            ###
            orig_data_source_list.append(batch.non_tensor_batch['data_source'][i])
            orig_index_list.append(batch.non_tensor_batch['index'][i])
            orig_ability_list.append(batch.non_tensor_batch['ability'][i])

            j += 1

        batch_dict_regen['input_ids'] = torch.tensor(input_ids_list)
        batch_dict_regen['attention_mask'] = torch.tensor(attention_mask_list)
        batch_dict_regen['position_ids'] = torch.tensor(position_ids_list)
        arr = np.empty(len(raw_prompt_ids_list), dtype=object)
        arr[:] = raw_prompt_ids_list
        batch_dict_regen['raw_prompt_ids'] = arr
        # batch_dict_regen['raw_prompt_ids'] = np.array(raw_prompt_ids_list, dtype=object)
        batch_dict_regen['data_source'] = np.array(data_source_list, dtype=object)
        batch_dict_regen['index'] = np.array(index_list, dtype=object)
        #batch_dict_regen['extra_info'] = batch.non_tensor_batch['extra_info'].copy()
        batch_dict_regen['reward_model'] = np.array(reward_model_list, dtype=object)
        batch_dict_regen['ability'] = np.array(ability_list, dtype=object)

        batch_dict_regen_orig['input_ids'] = torch.tensor(orig_input_ids_list)
        batch_dict_regen_orig['attention_mask'] = torch.tensor(orig_attention_mask_list)
        batch_dict_regen_orig['position_ids'] = torch.tensor(orig_position_ids_list)
        ori_arr = np.empty(len(orig_raw_prompt_ids_list), dtype=object)
        ori_arr[:] = orig_raw_prompt_ids_list
        batch_dict_regen_orig['raw_prompt_ids'] = ori_arr
        # batch_dict_regen_orig['raw_prompt_ids'] = np.array(orig_raw_prompt_ids_list, dtype=object)
        batch_dict_regen_orig['data_source'] = np.array(orig_data_source_list, dtype=object)
        batch_dict_regen_orig['index'] = np.array(orig_index_list, dtype=object)
        #batch_dict_regen_orig['extra_info'] = batch.non_tensor_batch['extra_info'].copy()
        batch_dict_regen_orig['reward_model'] = np.array(orig_reward_model_list, dtype=object)
        batch_dict_regen_orig['ability'] = np.array(orig_ability_list, dtype=object)

        ###
        batch_regen: DataProto = DataProto.from_single_dict(batch_dict_regen)
        batch_regen_orig: DataProto = DataProto.from_single_dict(batch_dict_regen_orig)

        return batch_regen, batch_regen_orig, reward_coef, break_point_list


    def create_key_prompt(self, batch, batch_regen, batch_regen_orig, locate_reward_tensor, sample_match, break_point_list):
        #
        locate_reward = torch.sum(locate_reward_tensor, dim=1)
        mask = locate_reward >= 1
        values = locate_reward[mask]
        indices = torch.nonzero(mask, as_tuple=True)[0]
        # 
        sorted_values, sorted_indices = torch.sort(values, descending=True)
        sorted_indices_list = indices[sorted_indices].tolist()# 
        batch_dict_key = {}
        input_ids_list = []
        attention_mask_list = []
        position_ids_list = []
        prompts_list = []
        responses_list = []
        reward_model_list = []
        data_source_list = []
        index_list = []
        ability_list = []
        uid_list = []

        i_loop = 0
        for e, i in enumerate(cycle(sorted_indices_list)):
            s = sample_match[i]#
            j_loop = i*self.config.actor_rollout_ref.rollout.n
            for j in range(self.config.actor_rollout_ref.rollout.n):
                if j != self.config.actor_rollout_ref.rollout.n - 1:
                    attention_mask_list.append(batch_regen.batch['attention_mask'][j_loop + j])
                    input_ids_list.append(batch_regen.batch['input_ids'][j_loop + j])
                    position_ids_list.append(batch_regen.batch['position_ids'][j_loop + j])
                    prompts_list.append(batch_regen.batch['prompts'][j_loop + j])
                    responses_list.append(batch_regen.batch['responses'][j_loop + j])
                    data_source_list.append(batch_regen.non_tensor_batch['data_source'][j_loop + j])
                    ability_list.append(batch_regen.non_tensor_batch['ability'][j_loop + j])
                    reward_model_list.append(batch_regen.non_tensor_batch['reward_model'][j_loop + j])
                    index_list.append(batch_regen.non_tensor_batch['index'][j_loop + j])
                    uid_list.append(batch_regen.non_tensor_batch['uid'][j_loop + j])
                else:
                    break_mark = len(self.tokenizer.encode(self.tokenizer.decode(batch.batch['responses'][s])[:break_point_list[i]]))
                    edit_atten = batch.batch['attention_mask'][s]
                    edit_atten[self.config.data.max_prompt_length:self.config.data.max_prompt_length + break_mark] = 0
                    attention_mask_list.append(edit_atten)
                    input_ids_list.append(batch.batch['input_ids'][s])
                    position_ids_list.append(batch.batch['position_ids'][s])
                    prompts_list.append(batch.batch['prompts'][s])
                    responses_list.append(batch.batch['responses'][s])
                    data_source_list.append(batch.non_tensor_batch['data_source'][s])
                    ability_list.append(batch.non_tensor_batch['ability'][s])
                    reward_model_list.append(batch.non_tensor_batch['reward_model'][s])
                    index_list.append(batch.non_tensor_batch['index'][s])
                    uid_list.append(batch.non_tensor_batch['uid'][s])
            
            i_loop += 1
            if i_loop == self.config.data.train_batch_size:
                break


        batch_dict_key['input_ids'] = torch.stack(input_ids_list)
        batch_dict_key['attention_mask'] = torch.stack(attention_mask_list)
        batch_dict_key['position_ids'] = torch.stack(position_ids_list)
        batch_dict_key['prompts'] = torch.stack(prompts_list)
        batch_dict_key['responses'] = torch.stack(responses_list)
        batch_dict_key['uid'] = np.array(uid_list, dtype=object)
        batch_dict_key['data_source'] = np.array(data_source_list, dtype=object)
        batch_dict_key['index'] = np.array(index_list, dtype=object)
        batch_dict_key['reward_model'] = np.array(reward_model_list, dtype=object)
        batch_dict_key['ability'] = np.array(ability_list, dtype=object)

        ###
        batch_key: DataProto = DataProto.from_single_dict(batch_dict_key)

        return batch_key


    def judge_reward(self, batch_judge, true_or_false):
        reward = torch.zeros(len(batch_judge.batch), self.config.data.max_response_length)
        for b in range(len(batch_judge.batch)):
            text = self.tokenizer.decode(batch_judge.batch['responses'][b][:batch_judge.batch['attention_mask'][b][-self.config.data.max_response_length:].sum()])
            pattern = r'####.*?(?=\n####|\n|$)'
            sections = re.findall(pattern, text, re.DOTALL)
            # 
            valid_sections = [s for s in sections if 'True' in s or 'False' in s]
            if valid_sections:
                last_valid_section = valid_sections[-1]
                if true_or_false[b] in last_valid_section:
                    reward[b][-1] = 0.5
                else:
                    reward[b][-1] = 0
            else:
                # 
                reward[b][-1] = 0
        reward[:, -1] *= torch.sum(self.reward_fn(batch_judge), dim=1)

        return reward


    def locate_reward(self, batch_locate, batch_regen, batch_regen_orig, reward_coef):
        reward = torch.zeros(len(batch_locate.batch), self.config.data.max_response_length)
        r_c = torch.zeros(len(batch_locate.batch), self.config.data.max_response_length)
        regen_reward = torch.sum(self.reward_fn(batch_regen), dim=1)
        regen_reward_2d = regen_reward.view(len(batch_locate.batch), self.config.actor_rollout_ref.rollout.n)
        regen_reward_1d = torch.sum(regen_reward_2d, dim=1)
        prev_winrate = torch.sum(regen_reward)/len(regen_reward)
        regen_orig_reward = torch.sum(self.reward_fn(batch_regen_orig), dim=1)
        regen_orig_reward_2d = regen_orig_reward.view(len(batch_locate.batch), self.config.actor_rollout_ref.rollout.n)
        regen_orig_reward_1d = torch.sum(regen_orig_reward_2d, dim=1)
        after_winrate = torch.sum(regen_orig_reward)/len(regen_orig_reward)

        # average_len = []
        for i in range(len(batch_locate.batch)):
            if regen_reward_1d[i] > regen_orig_reward_1d[i]:
                temp_reward = reward_coef[i] * min((regen_reward_1d[i] - regen_orig_reward_1d[i])/max(regen_orig_reward_1d[i], 0.5), 1)# + 0.5*answer_reward[i]
                if temp_reward >= 1:
                    reward[i][-1] = 0.5
                else:
                    reward[i][-1] = 0
                r_c[i][-1] = 1
                # if reward_coef[i] > 0:
                #     average_len.append(1/reward_coef[i])#
            else:
                reward[i][-1] = 0
        r_d = torch.sum(regen_reward_1d)-torch.sum(regen_orig_reward_1d)
        # average_len = sum(average_len)/len(average_len)
        max_indices = (torch.sum(reward, dim=1) == torch.max(torch.sum(reward, dim=1))).nonzero(as_tuple=True)[0]
        max_reward_len = 0
        if torch.sum(reward) != 0:
            for m in max_indices:
                max_reward_len += 1/math.sqrt(reward_coef[m])
            max_reward_len = max_reward_len/len(max_indices)
        return reward, r_c, r_d, prev_winrate, after_winrate, max_reward_len


    def fit(self):
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from verl.utils.tracking import Tracking
        from omegaconf import OmegaConf

        #breakpoint()
        logger = Tracking(project_name=self.config.trainer.project_name,
                          experiment_name=self.config.trainer.experiment_name,
                          default_backend=self.config.trainer.logger,
                          config=OmegaConf.to_container(self.config, resolve=True))

        self.global_steps = 0

        # load checkpoint before doing anything
        self._load_checkpoint()
        # we start from step 1
        self.global_steps += 1
        use_accuracy = True###
        #breakpoint()
        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}

                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # pop those keys for generation
                if 'multi_modal_inputs' in batch.non_tensor_batch.keys():
                    gen_batch = batch.pop(
                        batch_keys=['input_ids', 'attention_mask', 'position_ids'],
                        non_tensor_batch_keys=['raw_prompt_ids', 'multi_modal_data', 'multi_modal_inputs'],
                    )
                else:
                    gen_batch = batch.pop(
                        batch_keys=['input_ids', 'attention_mask', 'position_ids'],#
                        non_tensor_batch_keys=['raw_prompt_ids'],
                    )

                with _timer('step', timing_raw):
                    # generate a batch
                    ######################################################## 
                    iter_nums = 1###
                    while iter_nums >0:###
                        iter_nums -= 1###
                        with _timer('gen', timing_raw):
                            gen_batch_output = self.actor_rollout_wg.generate_sequences(gen_batch)#

                        if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                            with _timer('gen_max', timing_raw):
                                gen_baseline_batch = deepcopy(gen_batch)
                                gen_baseline_batch.meta_info['do_sample'] = False
                                gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)

                                batch = batch.union(gen_baseline_output)
                                reward_baseline_tensor = self.reward_fn(batch)
                                reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                                batch.pop(batch_keys=list(gen_baseline_output.batch.keys()))

                                batch.batch['reward_baselines'] = reward_baseline_tensor

                                del gen_baseline_batch, gen_baseline_output

                        batch.non_tensor_batch['uid'] = np.array([str(uuid.uuid4()) for _ in range(len(batch.batch))],
                                                                dtype=object)
                        # repeat to align with repeated responses in rollout
                        batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)#
                        batch = batch.union(gen_batch_output)

                        ##############################
                        do_loop = True
                        for r in range(len(batch.batch)):
                            if '####' not in self.tokenizer.decode(batch.batch['responses'][r][:batch.batch['attention_mask'][r][-self.config.data.max_response_length:].sum()]):
                                do_loop = False
                                iter_nums = 0
                                break
                        # if val_metrics['val/test_score/openai/gsm8k'] <= 0.82 and use_accuracy == True:
                        #     do_loop = False
                        # else:
                        #     use_accuracy = False
                        answer_reward_strict = torch.sum(self.reward_fn(batch), dim=1)
                        for b in range(len(batch.batch)):
                            if torch.sum(self.reward_fn(batch), dim=1)[b] == 1 or batch.non_tensor_batch['reward_model'][b]['ground_truth'] in self.tokenizer.decode(batch.batch['responses'][b][:batch.batch['attention_mask'][b][-self.config.data.max_response_length:].sum()]):
                                answer_reward_strict[b] = 1
                            else:
                                answer_reward_strict[b] = 0
                        if not (answer_reward_strict == 0).any():
                            do_loop = False
                            iter_nums = 0
                        if not (torch.sum(self.reward_fn(batch), dim=1) == 1).any():
                            do_loop = False
                            iter_nums = 0
                        if do_loop == True:
                            ###########################################################
                            #
                            batch_judge, s_list, true_or_false = self.create_judge_prompt(batch, answer_reward_strict)###
                            gen_batch_judge = batch_judge.pop(batch_keys=['input_ids', 'attention_mask', 'position_ids'],non_tensor_batch_keys=['raw_prompt_ids'],)
                            # gen_batch_judge.meta_info = {
                            #     'do_sample': False,
                            # }
                            ###
                            gen_batch_judge_output = self.actor_rollout_wg.generate_sequences(gen_batch_judge)
                            ###
                            uid = []
                            for s in s_list:
                                uid.append(batch.non_tensor_batch['uid'][s])
                            batch_judge.non_tensor_batch['uid'] = np.array(uid, dtype=object)
                            ###
                            batch_judge = batch_judge.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                            batch_judge = batch_judge.union(gen_batch_judge_output)

                            ########################################################### 
                            #
                            batch_locate, sample_match, sample_match_loop = self.create_locate_prompt(batch, answer_reward_strict)###
                            gen_batch_locate = batch_locate.pop(batch_keys=['input_ids', 'attention_mask', 'position_ids'],non_tensor_batch_keys=['raw_prompt_ids'],)
                            # gen_batch_locate.meta_info = {
                            #     'do_sample': False,
                            # }
                            ###
                            #breakpoint()
                            gen_batch_locate_output = self.actor_rollout_wg.generate_sequences(gen_batch_locate)
                            ###
                            uid = []
                            for sample in sample_match_loop:
                                uid.append(batch.non_tensor_batch['uid'][sample])
                            batch_locate.non_tensor_batch['uid'] = np.array(uid, dtype=object)
                            ###
                            batch_locate = batch_locate.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                            batch_locate = batch_locate.union(gen_batch_locate_output)

                            ########################################################### 
                            #
                            batch_regen, batch_regen_orig, reward_coef, break_point_list = self.create_regen_prompt(batch, batch_locate, sample_match)###
                            gen_batch_regen = batch_regen.pop(batch_keys=['input_ids', 'attention_mask', 'position_ids'],non_tensor_batch_keys=['raw_prompt_ids'],)
                            gen_batch_regen_orig = batch_regen_orig.pop(batch_keys=['input_ids', 'attention_mask', 'position_ids'],non_tensor_batch_keys=['raw_prompt_ids'],)
                            # gen_batch_regen.meta_info = {
                            #     'do_sample': False,
                            # }
                            ###
                            gen_batch_regen_output = self.actor_rollout_wg.generate_sequences(gen_batch_regen)
                            ###
                            gen_batch_regen_orig_output = self.actor_rollout_wg.generate_sequences(gen_batch_regen_orig)
                            ###
                            batch_regen.non_tensor_batch['uid'] = batch_locate.non_tensor_batch['uid'].copy()
                            batch_regen_orig.non_tensor_batch['uid'] = batch_locate.non_tensor_batch['uid'].copy()
                            ###
                            batch_regen = batch_regen.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                            batch_regen_orig = batch_regen_orig.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                            ###
                            batch_regen = batch_regen.union(gen_batch_regen_output)
                            batch_regen_orig = batch_regen_orig.union(gen_batch_regen_orig_output)

                            ##############################################################
                            #self._balance_batch(batch_judge, metrics=metrics)#

                            # compute global_valid tokens
                            batch_judge.meta_info['global_token_num'] = torch.sum(batch_judge.batch['attention_mask'], dim=-1).tolist()
                            batch_locate.meta_info['global_token_num'] = torch.sum(batch_locate.batch['attention_mask'], dim=-1).tolist()
                            batch_regen.meta_info['global_token_num'] = torch.sum(batch_regen.batch['attention_mask'], dim=-1).tolist()
                            batch_regen_orig.meta_info['global_token_num'] = torch.sum(batch_regen_orig.batch['attention_mask'], dim=-1).tolist()

                            old_judge_log_prob = self.actor_rollout_wg.compute_log_prob(batch_judge)#
                            batch_judge = batch_judge.union(old_judge_log_prob)
                            old_locate_log_prob = self.actor_rollout_wg.compute_log_prob(batch_locate)#
                            batch_locate = batch_locate.union(old_locate_log_prob)
                            # old_regen_log_prob = self.actor_rollout_wg.compute_log_prob(batch_regen)#
                            # batch_regen = batch_regen.union(old_regen_log_prob)
                            # old_regen_orig_log_prob = self.actor_rollout_wg.compute_log_prob(batch_regen_orig)#
                            # batch_regen_orig = batch_regen_orig.union(old_regen_orig_log_prob)

                            if self.use_reference_policy:
                                # compute reference log_prob
                                #with _timer('ref', timing_raw):
                                ref_judge_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch_judge)#
                                batch_judge = batch_judge.union(ref_judge_log_prob)
                                ref_locate_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch_locate)
                                batch_locate = batch_locate.union(ref_locate_log_prob)
                                # ref_regen_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch_regen)
                                # batch_regen = batch_regen.union(ref_regen_log_prob)
                                # ref_regen_orig_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch_regen_orig)
                                # batch_regen_orig = batch_regen_orig.union(ref_regen_orig_log_prob)

                            # compute values
                            if self.use_critic:
                                with _timer('values', timing_raw):
                                    values = self.critic_wg.compute_values(batch)
                                    batch = batch.union(values)

                            ############################################
                            #with _timer('adv', timing_raw):
                                # compute scores. Support both model and function-based.
                                # We first compute the scores using reward model. Then, we call reward_fn to combine
                                # the results from reward model and rule-based results.
                            if self.use_rm:
                                # we first compute reward model score
                                reward_tensor = self.rm_wg.compute_rm_score(batch)
                                batch = batch.union(reward_tensor)

                            # we combine with rule-based rm
                            #reward_tensor = self.reward_fn(batch)#
                            judge_reward_tensor = self.judge_reward(batch_judge, true_or_false)
                            # judge_reward_tensor = self.reward_fn(batch_judge)
                            batch_judge.batch['token_level_scores'] = judge_reward_tensor
                            locate_reward_tensor, r_c, r_d, prev_winrate, after_winrate, max_reward_len = self.locate_reward(batch_locate, batch_regen, batch_regen_orig, reward_coef)
                            batch_locate.batch['token_level_scores'] = locate_reward_tensor
                            error_recog = []
                            s_count = 0
                            for s in s_list:
                                if torch.sum(self.reward_fn(batch), dim=1)[s] == 0:
                                    for i in range(self.config.actor_rollout_ref.rollout.n):
                                        error_recog.append(torch.sum(judge_reward_tensor, dim=1)[s_count])
                                        s_count += 1
                                else:
                                    s_count += self.config.actor_rollout_ref.rollout.n
                            total_error_count = len(error_recog)
                            error_recog = torch.stack(error_recog)
                            error_count = torch.sum(error_recog)

                            if not self.config.actor_rollout_ref.actor.get('use_kl_loss', False):
                                batch, kl_metrics = apply_kl_penalty(batch,
                                                                    kl_ctrl=self.kl_ctrl,
                                                                    kl_penalty=self.config.algorithm.kl_penalty)
                                metrics.update(kl_metrics)
                            else:
                                batch_judge.batch['token_level_rewards'] = batch_judge.batch['token_level_scores']
                                batch_locate.batch['token_level_rewards'] = batch_locate.batch['token_level_scores']

                            # compute advantages, executed on the driver process 
                            batch_judge = compute_advantage(batch_judge,
                                                    adv_estimator=self.config.algorithm.adv_estimator,
                                                    gamma=self.config.algorithm.gamma,
                                                    lam=self.config.algorithm.lam,
                                                    num_repeat=self.config.actor_rollout_ref.rollout.n)
                            batch_locate = compute_advantage(batch_locate,
                                                    adv_estimator=self.config.algorithm.adv_estimator,
                                                    gamma=self.config.algorithm.gamma,
                                                    lam=self.config.algorithm.lam,
                                                    num_repeat=self.config.actor_rollout_ref.rollout.n)

                            #################################################
                            self._balance_batch(batch_judge, metrics=metrics)
                            self._balance_batch(batch_locate, metrics=metrics)
                            
                            # update critic
                            if self.use_critic:
                                with _timer('update_critic', timing_raw):
                                    critic_output = self.critic_wg.update_critic(batch)
                                critic_output_metrics = reduce_metrics(critic_output.meta_info['metrics'])
                                metrics.update(critic_output_metrics)

                            # implement critic warmup
                            if self.config.trainer.critic_warmup <= self.global_steps:
                                # update actor
                                #with _timer('update_actor', timing_raw):
                                actor_output = self.actor_rollout_wg.update_actor(batch_judge)#
                                actor_output = self.actor_rollout_wg.update_actor(batch_locate)
                                # actor_output_metrics = reduce_metrics(actor_output.meta_info['metrics'])
                                # metrics.update(actor_output_metrics)

                            ################################################

                            if False:#(torch.sum(locate_reward_tensor,dim = 1) >= 1).any():


                                batch_key = self.create_key_prompt(batch, batch_regen, batch_regen_orig, locate_reward_tensor, sample_match, break_point_list)

                                # self._balance_batch(batch_key, metrics=metrics)#

                                # compute global_valid tokens
                                batch_key.meta_info['global_token_num'] = torch.sum(batch_key.batch['attention_mask'], dim=-1).tolist()


                                old_log_prob_key = self.actor_rollout_wg.compute_log_prob(batch_key)
                                batch_key = batch_key.union(old_log_prob_key)

                                if self.use_reference_policy:
                                    # compute reference log_prob
                                    #with _timer('ref', timing_raw):
                                    ref_log_prob_key = self.ref_policy_wg.compute_ref_log_prob(batch_key)#
                                    batch_key = batch_key.union(ref_log_prob_key)

                                # compute values
                                if self.use_critic:
                                    # with _timer('values', timing_raw):
                                    values_key = self.critic_wg.compute_values(batch_key)
                                    batch_key = batch_key.union(values_key)

                                #with _timer('adv', timing_raw):
                                # compute scores. Support both model and function-based.
                                # We first compute the scores using reward model. Then, we call reward_fn to combine
                                # the results from reward model and rule-based results.
                                if self.use_rm:
                                    # we first compute reward model score
                                    reward_tensor = self.rm_wg.compute_rm_score(batch_key)
                                    batch_key = batch_key.union(reward_tensor)

                                # we combine with rule-based rm
                                reward_tensor = self.reward_fn(batch_key)#
                                batch_key.batch['token_level_scores'] = reward_tensor

                                # compute rewards. apply_kl_penalty if available
                                if not self.config.actor_rollout_ref.actor.get('use_kl_loss', False):
                                    batch_key, kl_metrics = apply_kl_penalty(batch_key,
                                                                        kl_ctrl=self.kl_ctrl,
                                                                        kl_penalty=self.config.algorithm.kl_penalty)
                                    metrics.update(kl_metrics)
                                else:
                                    batch_key.batch['token_level_rewards'] = batch_key.batch['token_level_scores']

                                # compute advantages, executed on the driver process 
                                batch_key = compute_advantage(batch_key,
                                                        adv_estimator=self.config.algorithm.adv_estimator,
                                                        gamma=self.config.algorithm.gamma,
                                                        lam=self.config.algorithm.lam,
                                                        num_repeat=self.config.actor_rollout_ref.rollout.n)

                                # update critic
                                if self.use_critic:
                                    with _timer('update_critic', timing_raw):
                                        critic_output = self.critic_wg.update_critic(batch_key)
                                    critic_output_metrics = reduce_metrics(critic_output.meta_info['metrics'])
                                    metrics.update(critic_output_metrics)

                                # # implement critic warmup
                                if self.config.trainer.critic_warmup <= self.global_steps:
                                    # update actor
                                    # with _timer('update_actor', timing_raw):
                                    actor_output = self.actor_rollout_wg.update_actor(batch_key)


                        ##############################################################
                        # balance the number of valid tokens on each dp rank.
                        # Note that this breaks the order of data inside the batch.
                        # Please take care when you implement group based adv computation such as GRPO and rloo
                        self._balance_batch(batch, metrics=metrics)#

                        # compute global_valid tokens
                        batch.meta_info['global_token_num'] = torch.sum(batch.batch['attention_mask'], dim=-1).tolist()

                        with _timer('old_log_prob', timing_raw):#
                            old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)#
                            batch = batch.union(old_log_prob)

                        if self.use_reference_policy:
                            # compute reference log_prob
                            with _timer('ref', timing_raw):
                                ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)#
                                batch = batch.union(ref_log_prob)

                        # compute values
                        if self.use_critic:
                            with _timer('values', timing_raw):
                                values = self.critic_wg.compute_values(batch)
                                batch = batch.union(values)

                        with _timer('adv', timing_raw):
                            # compute scores. Support both model and function-based.
                            # We first compute the scores using reward model. Then, we call reward_fn to combine
                            # the results from reward model and rule-based results.
                            if self.use_rm:
                                # we first compute reward model score
                                reward_tensor = self.rm_wg.compute_rm_score(batch)
                                batch = batch.union(reward_tensor)

                            # we combine with rule-based rm
                            reward_tensor = self.reward_fn(batch)#
                            batch.batch['token_level_scores'] = reward_tensor

                            # compute rewards. apply_kl_penalty if available
                            if not self.config.actor_rollout_ref.actor.get('use_kl_loss', False):
                                batch, kl_metrics = apply_kl_penalty(batch,
                                                                    kl_ctrl=self.kl_ctrl,
                                                                    kl_penalty=self.config.algorithm.kl_penalty)
                                metrics.update(kl_metrics)
                            else:
                                batch.batch['token_level_rewards'] = batch.batch['token_level_scores']

                            batch = compute_advantage(batch,
                                                    adv_estimator=self.config.algorithm.adv_estimator,
                                                    gamma=self.config.algorithm.gamma,
                                                    lam=self.config.algorithm.lam,
                                                    num_repeat=self.config.actor_rollout_ref.rollout.n)

                        # update critic
                        if self.use_critic:
                            with _timer('update_critic', timing_raw):
                                critic_output = self.critic_wg.update_critic(batch)
                            critic_output_metrics = reduce_metrics(critic_output.meta_info['metrics'])
                            metrics.update(critic_output_metrics)

                        # implement critic warmup
                        if self.config.trainer.critic_warmup <= self.global_steps:
                            # update actor
                            with _timer('update_actor', timing_raw):
                                actor_output = self.actor_rollout_wg.update_actor(batch)
                            actor_output_metrics = reduce_metrics(actor_output.meta_info['metrics'])
                            metrics.update(actor_output_metrics)

                    #############################################

                    # validate
                    if self.val_reward_fn is not None and self.config.trainer.test_freq > 0 and \
                        self.global_steps % self.config.trainer.test_freq == 0:
                        with _timer('testing', timing_raw):
                            val_metrics: dict = self._validate()
                        metrics.update(val_metrics)

                    if self.config.trainer.save_freq > 0 and \
                            self.global_steps % self.config.trainer.save_freq == 0:
                        with _timer('save_checkpoint', timing_raw):
                            self._save_checkpoint()

                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))

                # TODO: make a canonical logger that supports various backend
                logger.log(data=metrics, step=self.global_steps)

                self.global_steps += 1

                if self.global_steps >= self.total_training_steps:

                    # perform validation after training
                    if self.val_reward_fn is not None:
                        val_metrics = self._validate()
                        pprint(f'Final validation metrics: {val_metrics}')
                        logger.log(data=val_metrics, step=self.global_steps)
                    if self.config.trainer.save_freq > 0 and \
                            (self.global_steps - 1) % self.config.trainer.save_freq != 0:
                        with _timer('save_checkpoint', timing_raw):
                            self._save_checkpoint()
                    return
