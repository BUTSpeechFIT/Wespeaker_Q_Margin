# Copyright (c) 2021 Hongji Wang (jijijiang77@gmail.com)
#               2022 Chengdong Liang (liangchengdong@mail.nwpu.edu.cn)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import tableprint as tp

import torch
import torchnet as tnt
from wespeaker.dataset.dataset_utils import apply_cmvn, spec_aug


def run_epoch(dataloader, epoch_iter, model, criterion, optimizer, scheduler,
              margin_scheduler, epoch, logger, scaler, device, configs):
    model.train()
    # By default use average pooling
    loss_meter = tnt.meter.AverageValueMeter()
    acc_meter = tnt.meter.ClassErrorMeter(accuracy=True)

    # MODIFIED: Get accumulation factor
    accum_steps = configs.get('gradient_accumulation', 1)
    # MODIFIED: Check if we are accumulating
    is_accumulating = accum_steps > 1
    # MODIFIED: If accumulating, zero grad at the start of the epoch
    if is_accumulating:
        optimizer.zero_grad()

    frontend_type = configs['dataset_args'].get('frontend', 'fbank')
    for i, batch in enumerate(dataloader):
        cur_iter = (epoch - 1) * epoch_iter + i
        scheduler.step(cur_iter)
        margin_scheduler.step(cur_iter)

        utts = batch['key']
        targets = batch['label']
        targets = targets.long().to(device)  # (B)
        if frontend_type == 'fbank':
            features = batch['feat']  # (B,T,F)
            features = features.float().to(device)
        else:  # 's3prl'
            wavs = batch['wav']  # (B,1,W)
            wavs = wavs.squeeze(1).float().to(device)  # (B,W)
            wavs_len = torch.LongTensor([wavs.shape[1]]).repeat(
                wavs.shape[0]).to(device)  # (B)
            with torch.cuda.amp.autocast(enabled=configs['enable_amp']):
                features, _ = model.module.frontend(wavs, wavs_len)

        with torch.cuda.amp.autocast(enabled=configs['enable_amp']):
            # apply cmvn
            if configs['dataset_args'].get('cmvn', True):
                features = apply_cmvn(
                    features, **configs['dataset_args'].get('cmvn_args', {}))
            # spec augmentation
            if configs['dataset_args'].get('spec_aug', False):
                features = spec_aug(features, **configs['spec_aug_args'])

        with torch.cuda.amp.autocast(enabled=configs['enable_amp']):
            outputs = model(features)  # (embed_a,embed_b) in most cases
            embeds = outputs[-1] if isinstance(outputs, tuple) else outputs
            outputs = model.module.projection(embeds, targets)
            if isinstance(outputs, tuple):
                outputs, loss = outputs
            if isinstance(outputs, list):
                loss = criterion(outputs[0], targets, outputs[1])
                outputs = outputs[0]
            else:
                loss = criterion(outputs, targets)

            # MODIFIED: Normalize loss for accumulation to keep gradients stable
            if is_accumulating:
                loss = loss / accum_steps

        # loss, acc
        # MODIFIED: loss_meter.add uses the normalized loss value for logging
        loss_meter.add(loss.item() * accum_steps)
        acc_meter.add(outputs.cpu().detach().numpy(), targets.cpu().numpy())

        # scaler does nothing here if enable_amp=False
        scaler.scale(loss).backward()

        # MODIFIED: Only step the optimizer/scaler every 'accum_steps' batches
        if (i + 1) % accum_steps == 0 or (i + 1) == epoch_iter:
            scaler.step(optimizer)
            # updata the model
            scaler.update()
            # MODIFIED: Zero gradients after the update, unless we break next
            if (i + 1) != epoch_iter:
                optimizer.zero_grad()

        # log
        if (i + 1) % configs['log_batch_interval'] == 0:
            logger.info(
                tp.row((epoch, i + 1, scheduler.get_lr(),
                        margin_scheduler.get_margin()) +
                       (loss_meter.value()[0], acc_meter.value()[0]),
                       width=10,
                       style='grid'))

        if (i + 1) == epoch_iter:
            break

    # MODIFIED: Handle case where last step accumulated but didn't perform an update
    # The gradients would have been calculated inside the loop, so we perform the final step
    if is_accumulating and (i + 1) % accum_steps != 0:
        scaler.step(optimizer)
        scaler.update()

    logger.info(
        tp.row(
            (epoch, i + 1, scheduler.get_lr(), margin_scheduler.get_margin()) +
            (loss_meter.value()[0], acc_meter.value()[0]),
            width=10,
            style='grid'))
