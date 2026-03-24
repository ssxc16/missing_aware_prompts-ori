import torch
import torch.nn as nn
import pytorch_lightning as pl
import vilt.modules.vision_transformer_prompts as vit

from transformers.models.bert.modeling_bert import BertConfig, BertEmbeddings
from vilt.modules import heads, objectives, vilt_utils

class ViLTransformerSS(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters()

        bert_config = BertConfig(
            vocab_size=config["vocab_size"],
            hidden_size=config["hidden_size"],
            num_hidden_layers=config["num_layers"],
            num_attention_heads=config["num_heads"],
            intermediate_size=config["hidden_size"] * config["mlp_ratio"],
            max_position_embeddings=config["max_text_len"],
            hidden_dropout_prob=config["drop_rate"],
            attention_probs_dropout_prob=config["drop_rate"],
        )
        
        self.text_embeddings = BertEmbeddings(bert_config)
        self.text_embeddings.apply(objectives.init_weights)

        self.token_type_embeddings = nn.Embedding(2, config["hidden_size"])
        self.token_type_embeddings.apply(objectives.init_weights)

        if self.hparams.config["load_path"] == "":
            self.transformer = getattr(vit, self.hparams.config["vit"])(
                pretrained=True, config=self.hparams.config
            )
        else:
            self.transformer = getattr(vit, self.hparams.config["vit"])(
                pretrained=False, config=self.hparams.config
            )

        self.pooler = heads.Pooler(config["hidden_size"])
        self.pooler.apply(objectives.init_weights)

        if config["loss_names"]["mlm"] > 0:
            self.mlm_score = heads.MLMHead(bert_config)
            self.mlm_score.apply(objectives.init_weights)

        if config["loss_names"]["itm"] > 0:
            self.itm_score = heads.ITMHead(config["hidden_size"])
            self.itm_score.apply(objectives.init_weights)

        if config["loss_names"]["mpp"] > 0:
            self.mpp_score = heads.MPPHead(bert_config)
            self.mpp_score.apply(objectives.init_weights)

        # ===================== Downstream ===================== #
        if (
            self.hparams.config["load_path"] != ""
            and not self.hparams.config["test_only"]
            and not self.hparams.config["finetune_first"]
        ):
# 
            ckpt = torch.load(self.hparams.config["load_path"], map_location="cpu")
            state_dict = ckpt["state_dict"]
            # since the pre-trained max_text_len is 40,
            # we upsample the weight of position embedding to determined max_text_len
            if config["max_text_len"] != 40:
                state_dict['text_embeddings.position_ids'] = torch.Tensor(range(config["max_text_len"])).long().view(1,-1)
                pos_emb = state_dict['text_embeddings.position_embeddings.weight']
                pos_emb = torch.nn.functional.interpolate(pos_emb.view(1,1,40,768), size=(config["max_text_len"],768), mode='bilinear').squeeze()
                state_dict['text_embeddings.position_embeddings.weight'] = pos_emb
            self.load_state_dict(state_dict, strict=False)

        hs = self.hparams.config["hidden_size"]

        if self.hparams.config["loss_names"]["hatememes"] > 0:
            cls_num = self.hparams.config["hatememes_class_num"]
            self.hatememes_classifier = nn.Sequential(
                nn.Linear(hs, hs * 2),
                nn.LayerNorm(hs * 2),
                nn.GELU(),
                nn.Linear(hs * 2, cls_num),
            )
            self.hatememes_classifier.apply(objectives.init_weights)
            
        if self.hparams.config["loss_names"]["food101"] > 0:
            cls_num = self.hparams.config["food101_class_num"]
            self.food101_classifier = nn.Sequential(
                nn.Linear(hs, hs * 2),
                nn.LayerNorm(hs * 2),
                nn.GELU(),
                nn.Linear(hs * 2, cls_num),
            )
            self.food101_classifier.apply(objectives.init_weights)               
            
        if self.hparams.config["loss_names"]["mmimdb"] > 0:
            cls_num = self.hparams.config["mmimdb_class_num"]
            self.mmimdb_classifier = nn.Sequential(
                nn.Linear(hs, hs * 2),
                nn.LayerNorm(hs * 2),
                nn.GELU(),
                nn.Linear(hs * 2, cls_num),
            )
            self.mmimdb_classifier.apply(objectives.init_weights)  
            
        if self.hparams.config["load_path"] != "" and self.hparams.config["finetune_first"]:
            ckpt = torch.load(self.hparams.config["load_path"], map_location="cpu")
            state_dict = ckpt["state_dict"]
            self.load_state_dict(state_dict, strict=False)            
            print("use pre-finetune model")
  
        self.prompt_type = self.hparams.config["prompt_type"]
        prompt_length = self.hparams.config["prompt_length"]
        self.prompt_length = prompt_length
        embed_dim = self.hparams.config["hidden_size"]
        self.learnt_p = self.hparams.config["learnt_p"]
        self.learnt_q = self.hparams.config["learnt_q"]
        self.align_loss = self.hparams.config["align_loss"]
        self.query_len = self.hparams.config["query_length"]
        self.prompt_layers = self.hparams.config["prompt_layers"]
        self.multi_layer_prompt = self.hparams.config["multi_layer_prompt"]
        prompt_num = len(self.prompt_layers) if self.multi_layer_prompt else 1
        from timm.models.layers import trunc_normal_

        complete_prompt = torch.zeros(prompt_num, prompt_length, embed_dim)
        complete_prompt[:,0:1,:].fill_(1)            
        if self.learnt_p and self.prompt_type == 'attention':
            complete_prompt[:,prompt_length//2:prompt_length//2+1,:].fill_(1)
        self.complete_prompt = nn.Parameter(complete_prompt)

        missing_text_prompt = torch.zeros(prompt_num, prompt_length, embed_dim)
        missing_text_prompt[:,2:3,:].fill_(1)            
        if self.learnt_p and self.prompt_type == 'attention':
            missing_text_prompt[:,prompt_length//2+2:prompt_length//2+3,:].fill_(1)
        self.missing_text_prompt = nn.Parameter(missing_text_prompt)
        self.text_query = nn.Parameter(torch.zeros(query_len, embed_dim))
        missing_img_prompt = torch.zeros(prompt_num, prompt_length, embed_dim)
        missing_img_prompt[:,1:2,:].fill_(1)            
        if self.learnt_p and self.prompt_type == 'attention':
            missing_img_prompt[:,prompt_length//2+1:prompt_length//2+2,:].fill_(1)
        self.missing_img_prompt = nn.Parameter(missing_img_prompt)
        self.img_query = nn.Parameter(torch.zeros(query_len, embed_dim))

        if not self.learnt_p:
            self.complete_prompt.requires_grad=False
            self.missing_text_prompt.requires_grad=False           
            self.missing_img_prompt.requires_grad=False

        if not self.learnt_q:
            self.img_query.requires_grad=False
            self.text_query.requires_grad=False
        print(self.complete_prompt)
        print(self.missing_img_prompt)
        print(self.missing_text_prompt)
        print(self.missing_text_query)
        print(self.missing_img_query)

        for param in self.transformer.parameters():
            param.requires_grad=False
        for param in self.text_embeddings.parameters():
            param.requires_grad=False
        for param in self.token_type_embeddings.parameters():
            param.requires_grad=False

        vilt_utils.set_metrics(self)
        self.current_tasks = list()

        # ===================== load downstream (test_only) ======================

        if self.hparams.config["load_path"] != "" and self.hparams.config["test_only"]:
            ckpt = torch.load(self.hparams.config["load_path"], map_location="cpu")
            state_dict = ckpt["state_dict"]
            self.load_state_dict(state_dict, strict=False)
        self.records = {}

    def interpolate_tokens(placeholder, target_len):
        """
        使用 1D 插值将 shape [L, D] 的 token 序列插值为 [target_len, D]

        Args:
            placeholder (torch.Tensor): 形状为 [L, D] 的 learnable placeholder
            target_len (int): 目标序列长度（例如 196）

        Returns:
            torch.Tensor: 插值后的张量，形状为 [target_len, D]
        """
        if placeholder.size(0) == target_len:
            return placeholder  # 长度一致，无需插值

        # 扩展维度以便使用 interpolate: [1, D, L] -> 插值 -> [1, D, target_len]
        placeholder_expanded = placeholder.unsqueeze(0).transpose(1, 2)  # [1, D, L]

        # 使用线性插值沿 sequence 维度（即 L → target_len）
        interpolated = F.interpolate(
            placeholder_expanded,
            size=target_len,
            mode='linear',
            align_corners=True,
            scale_factor=None
        )  # 输出 [1, D, target_len]

        # 恢复形状: [1, D, target_len] -> [target_len, D]
        result = interpolated.transpose(1, 2).squeeze(0)  # [target_len, D]

        return result

    def infer(
        self,
        batch,
        mask_text=False,
        mask_image=False,
        image_token_type_idx=1,
        image_embeds=None,
        image_masks=None,
        is_train=None,
    ):
        # 根据image_token_type_idx确定图像数据的键名
        # 如果batch中存在对应的image键，则使用该键；否则默认使用"image"键
        if f"image_{image_token_type_idx - 1}" in batch:
            imgkey = f"image_{image_token_type_idx - 1}"
        else:
            imgkey = "image"
        do_mlm = "_mlm" if mask_text else ""
        text_ids = batch[f"text_ids{do_mlm}"]
        text_labels = batch[f"text_labels{do_mlm}"]
        text_masks = batch[f"text_masks"]
        text_embeds = self.text_embeddings(text_ids)
        img = batch[imgkey][0]
        txt_complete = batch[f"text_ids{do_mlm}"]
        txt_complete_embeds = self.text_embeddings(txt_complete)
        img_complete = batch["img_complete"][0]
        # 如果没有提供图像嵌入和图像掩码，则需要从原始图像数据生成这些信息
        if image_embeds is None and image_masks is None:
            # 使用视觉转换器的visual_embed方法处理图像数据
            # 提取图像嵌入、图像掩码、补丁索引和图像标签

            (
                image_embeds,     # 图像的嵌入表示
                image_masks,      # 图像的掩码（用于标记有效区域）
                patch_index,      # 图像补丁的索引
                image_labels,     # 图像标签（如果进行掩码图像预测任务）
            ) = self.transformer.visual_embed(
                img,                                    # 输入图像数据
                max_image_len=self.hparams.config["max_image_len"],  # 最大图像长度限制
                mask_it=mask_image,                     # 是否进行图像掩码处理
            )
        else:
            # 如果已经提供了图像嵌入和图像掩码，则不需要生成补丁索引和图像标签
            # 将它们设置为None
            patch_index, image_labels = (
                None,
                None,
            )
        if self.align_loss:
            (
                image_complete_embeds,  # 图像的嵌入表示
                image_complete_masks,  # 图像的掩码（用于标记有效区域）
                patch_complete_index,  # 图像补丁的索引
                image_complete_labels,  # 图像标签（如果进行掩码图像预测任务）
            ) = self.transformer.visual_embed(
                img,  # 输入图像数据
                max_image_len=self.hparams.config["max_image_len"],  # 最大图像长度限制
                mask_it=mask_image,  # 是否进行图像掩码处理
            )
        else:
            image_complete_embeds = []
        image_embeds_list = []
        image_masks_list = []
        for idx in range(len(img)):  # B 是 batch size
            mtype = batch["missing_type"][idx]

            if mtype == 2:  # 缺少图像
                # 使用 learnable 图像占位符
                img_emb = self.img_query  # [L, D]
                img_emb = interpolate_tokens(img_emb, image_embeds[idx].size(0))
                img_msk = torch.ones(img_emb.size(0), dtype=torch.long)
                text_emb = text_embeds[idx]
            elif mtype == 1: # 缺少文本
                text_emb = self.text_query
                text_emb = interpolate_tokens(text_emb, text_embeds[idx].size(0))
                img_emb = image_embeds[idx]
                img_msk = image_masks[idx]
            else: # 原始输入
                img_emb = image_embeds[idx]     # 图像的嵌入表示
                img_msk = image_masks[idx]
                text_emb = text_embeds[idx]
            image_embeds_list.append(img_emb.unsqueeze(0))
            image_masks_list.append(img_msk.unsqueeze(0))
            text_embeds_list.append(text_emb.unsqueeze(0))

        image_embeds = torch.cat(image_embeds_list, dim=0)
        image_masks = torch.cat(image_masks_list, dim=0)
        text_embeds = torch.cat(text_embeds_list, dim=0)
        text_masks = batch["text_masks"]

        text_embeds, image_embeds = (
            text_embeds + self.token_type_embeddings(torch.zeros_like(text_masks)),
            image_embeds
            + self.token_type_embeddings(
                torch.full_like(image_masks, image_token_type_idx)
            ),
        )

        if self.align_loss:
            # 获取原始embeeding
            txt_complete_embeds, image_complete_embeds = (
                txt_complete_embeds + self.token_type_embeddings(torch.zeros_like(text_masks)),
                image_complete_embeds
                + self.token_type_embeddings(
                    torch.full_like(image_masks, image_token_type_idx)
                ),
            )


        # instance wise missing aware prompts
        prompts = None
        for idx in range(len(img)):
            if batch["missing_type"][idx] == 0:
                prompt = self.complete_prompt        
            elif batch["missing_type"][idx] == 1:
                prompt = self.missing_text_prompt
            elif batch["missing_type"][idx] == 2:
                prompt = self.missing_img_prompt
                
            if prompt.size(0) != 1:
                prompt = prompt.unsqueeze(0)
            
            if prompts is None:
                prompts = prompt
            else:
                prompts = torch.cat([prompts, prompt], dim=0)
        # attention 没吊用
        if self.learnt_p:
            if self.prompt_type=='attention':
                prompt_masks = torch.ones(prompts.shape[0], self.prompt_length//2, dtype=prompts.dtype, device=prompts.device).long()
            elif self.prompt_type=='input':
                # VPT
                prompt_masks = torch.ones(prompts.shape[0], self.prompt_length*len(self.prompt_layers), dtype=prompts.dtype, device=prompts.device).long()
        else:
            prompt_masks = torch.ones(prompts.shape[0], self.prompt_length, dtype=prompts.dtype, device=prompts.device).long()   


        co_masks = torch.cat([prompt_masks, text_masks, image_masks], dim=1)
        co_embeds = torch.cat([text_embeds, image_embeds], dim=1)
        x = co_embeds.detach()
        co_complete_embeds = torch.cat([txt_complete_embeds, image_complete_embeds], dim=1)
        x1 = co_complete_embeds.detach()
        for i, blk in enumerate(self.transformer.blocks):
            if i in self.prompt_layers:
                if self.multi_layer_prompt:
                    x, _attn = blk(x, mask=co_masks, 
                                   prompts=prompts[:,self.prompt_layers.index(i)], 
                                   learnt_p=self.learnt_p,
                                   prompt_type=self.prompt_type)

                else:
                    x, _attn = blk(x, mask=co_masks, prompts=prompts, learnt_p=self.learnt_p)
            else:
                x, _attn = blk(x, mask=co_masks)
        if self.align_loss:
            for i, blk in enumerate(self.transformer.blocks):
                if i in self.prompt_layers:
                    if self.multi_layer_prompt:
                        x1, _attn = blk(x1, mask=co_masks,
                                        prompts=prompts[:, self.prompt_layers.index(i)],
                                        learnt_p=self.learnt_p,
                                        prompt_type=self.prompt_type)

                else:
                    x1, _attn = blk(x, mask=co_masks, prompts=prompts, learnt_p=self.learnt_p)
            else:
                x1, _attn = blk(x1, mask=co_masks)

        x = self.transformer.norm(x)
        x1 = self.transformer.norm(x1)
        
        if self.prompt_type == 'input':
            total_prompt_len = len(self.prompt_layers)* prompts.shape[-2]
        elif self.prompt_type == 'attention':
            total_prompt_len = prompts.shape[-2]
        
        text_feats, image_feats = (
            x[:,total_prompt_len : total_prompt_len+text_embeds.shape[1]],
            x[:, total_prompt_len+text_embeds.shape[1] :],
        )
        if self.prompt_type == 'input':
            cls_feats = self.pooler(x[:,total_prompt_len:total_prompt_len+1])   
#         cls_feats = self.pooler(x[:,:prompts.size(1)].mean(dim=1,keepdim=True))
        elif self.prompt_type == 'attention':
            cls_feats = self.pooler(x)

        if self.align_loss:
            txt_complete_feats, img_complete_feats = (
                x1[:, total_prompt_len: total_prompt_len + text_embeds.shape[1]],
                x1[:, total_prompt_len + text_embeds.shape[1]:],
            )
            if self.prompt_type == 'input':
                cls_complete_feats = self.pooler(x1[:, total_prompt_len:total_prompt_len + 1])
                #         cls_feats = self.pooler(x[:,:prompts.size(1)].mean(dim=1,keepdim=True))
            elif self.prompt_type == 'attention':
                cls_complete_feats = self.pooler(x1)

            ret = {
                "text_feats": text_feats,
                "image_feats": image_feats,
                "cls_feats": cls_feats,
                "raw_cls_feats": x[:, 0],
                "image_labels": image_labels,
                "image_masks": image_masks,
                "text_labels": text_labels,
                "text_ids": text_ids,
                "text_masks": text_masks,
                "patch_index": patch_index,
                "txt_complete_feats": txt_complete_feats,
                "img_complete_feats": img_complete_feats,
                "cls_complete_feats": cls_complete_feats
            }
            return ret
        ret = {
            "text_feats": text_feats,
            "image_feats": image_feats,
            "cls_feats": cls_feats,
            "raw_cls_feats": x[:, 0],
            "image_labels": image_labels,
            "image_masks": image_masks,
            "text_labels": text_labels,
            "text_ids": text_ids,
            "text_masks": text_masks,
            "patch_index": patch_index
        }

        return ret

    def forward(self, batch):
        ret = dict()
        if len(self.current_tasks) == 0:
            ret.update(self.infer(batch))
            return ret

        # Masked Language Modeling
        if "mlm" in self.current_tasks:
            ret.update(objectives.compute_mlm(self, batch))

        # Masked Patch Prediction
        if "mpp" in self.current_tasks:
            ret.update(objectives.compute_mpp(self, batch))

        # Image Text Matching
        if "itm" in self.current_tasks:
            ret.update(objectives.compute_itm_wpa(self, batch))
            
        # Binary classification for Hateful Memes
        if "hatememes" in self.current_tasks:
            ret.update(objectives.compute_hatememes(self, batch))
            
        # Multi-label classification for MM-IMDb
        if "mmimdb" in self.current_tasks:
            ret.update(objectives.compute_mmimdb(self, batch))
            
        # Classification for Food101
        if "food101" in self.current_tasks:
            ret.update(objectives.compute_food101(self, batch))
        if self.align_loss:
            ret.update(objectives.compute_align_loss(self, batch))

        return ret

    def training_step(self, batch, batch_idx):
        vilt_utils.set_task(self)
        output = self(batch)
        total_loss = sum([v for k, v in output.items() if "loss" in k])

        return total_loss

    def training_epoch_end(self, outs):
        vilt_utils.epoch_wrapup(self)

    def validation_step(self, batch, batch_idx):
        vilt_utils.set_task(self)
        output = self(batch)

    def validation_epoch_end(self, outs):
        vilt_utils.epoch_wrapup(self)
#         print('missing_img:', self.missing_img_prompt[0,0:3,0:8])
#         print('missing_text:', self.missing_text_prompt[0,0:3,0:8])
#         print('complete:', self.complete_prompt[0,0:3,0:8])

    def test_step(self, batch, batch_idx):
        vilt_utils.set_task(self)
        output = self(batch)
        ret = dict()

        if self.hparams.config["loss_names"]["vqa"] > 0:
            ret.update(objectives.vqa_test_step(self, batch, output))

        return ret

    def test_epoch_end(self, outs):
        model_name = self.hparams.config["load_path"].split("/")[-1][:-5]

        if self.hparams.config["loss_names"]["vqa"] > 0:
            objectives.vqa_test_wrapup(outs, model_name)
        vilt_utils.epoch_wrapup(self)

    def configure_optimizers(self):
        return vilt_utils.set_schedule(self)
