#!/usr/bin/env bash

# 运行本代码前请先安装quake-client客户端
# 安装方法见文档: https://yuque.antfin-inc.com/ulgf01/bbe97u/qxwvgv

cur_dir=$(cd `dirname $0` | pwd)
#if [[ $# -lt 1 ]] ; then
#    echo "Usage: $0 [model_name]"
#    exit 1
#fi:
sh update.sh
# oss 信息修改为自己的
model_name="missing_modality"
code_path="git@gitlab.alibaba-inc.com:zhoupenghui.zph/missing_modality.git"
# 用户的工号
user_id="451461"
timestamp=$(date +%Y%m%d%H%M%S)
instance_num=4
train_image='reg.docker.alibaba-inc.com/algorithm/quake:torch-1.11.0-cuda113-cudnn8-centos7-train-v2.0'
#train_image='reg.docker.alibaba-inc.com/algorithm/quake:torch-1.11.0-cuda113-cudnn8-centos7-train-v2.0'
#-Small
# lazada
#2080Ti-Mem
#A100