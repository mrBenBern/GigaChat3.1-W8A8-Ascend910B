

===== pc-concurrency-cn :: vllm prefix caching 并发 错误 回答 错乱 =====
credits: 3 | total: 22
- [Bug]: enable_prefix_caching error · Issue #7866 · vllm-project/vllm
  https://github.com/vllm-project/vllm/issues/7866
  Flags:                           fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp l
- vllm 调优参数（2）--enable-prefix-caching
  https://www.cnblogs.com/aibi1/p/19506752
  当两个请求在 token 序列层面 存在完全一致的前缀时，vLLM 会复用该前缀对应的 KV Cache，跳过这部分 token 的 Prefill 计算。 关键点只有一个： ...二、Prefix Caching 在 vLLM 中到底做了什么 1️⃣ 没开 Prefix Caching（你现在的状态） 每个请求： ...Prefill 阶段： - 所有 t
- 自定义多模态模型注册集成到vllm的问题一个问题反馈
  https://discuss.vllm.ai/t/vllm/1327
  临时解决方案是通过–no-enable-prefix-caching参数关闭前缀缓存，等待后续vLLM修复多模态下Prefix Caching的支持【详见相关issue】。 此外，vLLM官方文档明确指出，Prefix Caching的哈希应包含多模态输入的唯一标识，否则会混淆不同图片的缓存块，导致推理错误。 目前vLLM V1的EncoderCacheMa
- How to adjust prefix-caching timeout
  https://discuss.vllm.ai/t/how-to-adjust-prefix-caching-timeout/1663#%3A~%3Atext%3DYou%20can%20only%20fully%20disable%2Cand%20API%20for%20cache%20reset.
  vLLM’s prefix cache (automatic prefix caching) reuses cached key-value (KV) blocks for identical token prefixes, such as the same system prompt, to speed up inference. However, if 
- vllm-project,vllm
  https://git.chanpinqingbaoju.com/vllm-project/vllm/issues/2729
  Have you address this issue? from vllm. Not yet. from vllm. Same problem! Have you address this bug? from vllm...but when setting the prefix_pos<=15, it's running from vllm...Since
- LLM 上下文压缩漫谈
  https://counter2015.com/2025/10/10/context_optimize/
  [prefix_pt1](https://counter2015.com/picture/llm/prefix_pt1.png) ▲ 图片来源：vLLM Blog 感兴趣的读者可以参考 vllm 框架对于前缀缓存实现细节的文章 顺带一提，不正确地实现 prompt caching 可能会引发问题，不同的前缀令牌仍然有可能具有相同的哈希值。
- vLLM's Automatic Prefix Caching
  https://packet.ai/blog/vllm-prefix-caching
  System prompt caching is the most common real-world case: nearly every production deployment sends the same system prompt on every call, and it's exactly the kind of static prefix 
- Xinference项目中vLLM引擎参数配置问题解析
  https://blog.csdn.net/gitblog_01427/article/details/150544371
  参数名称差异： - 正确的vLLM参数名称：enable_prefix_caching - Web UI中显示的错误参数名称：enable_prefix_cache - ...prefix caching技术原理： prefix caching是一种优化技术，特别适用于处理具有相同提示词前缀的并发请求。 当多个请求共享相同的前缀时，vLLM可以缓存这些前缀的
- AIBrix：大模型推理平台的弹性调度与缓存感知方案
  https://blog.csdn.net/weixin_29056781/article/details/165946207
  vLLM 侧的 prefix caching 必须显式开启  。 默认情况下 vLLM 的 enable_prefix_caching ...如果这个没开，网关侧算得再准也没用，请求发过去照样要重新算 prefill。
- Vllm Prefix Caching Explained
  https://www.restack.io/p/vllm-answer-prefix-caching-cat-ai
  vllm_engine = VLLMEngine(enable_prefix_caching=True) How APC Works ...This approach maintains a global hash table of all physical blocks, enabling shared prefix blocks across multi


===== pc-ascend-disable :: vllm-ascend prefix cache 关闭 建议 并发 =====
credits: 3 | total: 47
- [BugFix] Address PrefillCacheHit state to fix prefix cache accuracy bug
  https://github.com/vllm-project/vllm-ascend/commit/f286265791cc6a770ce07a48daf6dab096c0cc3c
  "Unexpected path reached, AscendMLAImpl should only have PrefillNoCache, ChunkedPrefill and SpecDecoding scenario in forward prefill, please file a bug to vllm-ascend !" 840 + "Une
- vLLM-Ascend
  https://deepwiki.com/vllm-project/vllm-ascend
  vLLM-Ascend (vllm-ascend) is a community-maintained hardware plugin that enables vLLM to run seamlessly on Ascend NPUs...The plugin allows popular large language models—including T
- vllm-ascend
  https://docs.vllm.ai/projects/ascend/en/v0.7.3.post1/tutorials/single_npu.html
  ##### Update the vllm-ascend image export IMAGE=quay.io/ascend/vllm-ascend:v0.7.3.post1 ...--name vllm-ascend \ ...-v /etc/ascend_install.info:/etc/ascend_install.info \
- quay.io/ascend/vllm-ascend:v0.8.5rc1 linux/amd64
  https://docker.aityp.com/image/quay.io/ascend/vllm-ascend%3Av0.8.5rc1
  "ATB_STREAM_SYNC_EVERY_KERNEL_ENABLE=0", "ATB_STREAM_SYNC_EVERY_RUNNER_ENABLE=0", "ATB_STREAM_SYNC_EVERY_OPERATION_ENABLE=0", "ATB_OPSRUNNER_SETUP_CACHE_ENABLE=1",
- 安装 vllm-ascend
  https://docs.vllm.ai/projects/ascend/zh-cn/latest/installation.html
  ##### Update the vllm-ascend image ... # export IMAGE=quay.io/ascend/vllm-ascend:v0.11.0rc1-openeuler ... # export IMAGE=quay.io/ascend/vllm-ascend:v0.11.0rc1 export IMAGE=quay.io/
- vllm 调优参数（2）--enable-prefix-caching
  https://www.cnblogs.com/aibi1/p/19506752
  --enable-prefix-caching并不是“字符串相同就直接命中 KV Cache” 而是： 当两个请求在 token 序列层面 存在完全一致的前缀时，vLLM 会复用该前缀对应的 KV Cache，跳过这部分 token 的 Prefill 计算。 关键点只有一个： ...[ token1, token2, token3,  ..., token
- vllm-ascend/Dockerfile.a3.openEuler at main
  https://gitea.cncfstack.com/vLLM/vllm-ascend/src/branch/main/Dockerfile.a3.openEuler
  | # Install vllm-ascend | | | RUN export PIP_EXTRA_INDEX_URL=https://mirrors.huaweicloud.com/ascend/repos/pypi && \ | | ...|     export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/
- vLLM Ascend Release Notes
  https://vllm-ascend.readthedocs.io/zh-cn/latest/user_guide/release_notes.html
  - 新增了一个环境变量 - VLLM_ASCEND_ENABLE_TOPK_TOPP_OPTIMIZATION，用于提升 topk-topp 采样的性能... - Ascend 调度器现在支持前缀缓存... - Pipeline parallel does not work with ray and graph mode: https://github.co
- vllm-ascend 1/2 -单机推理
  https://www.cnblogs.com/mar/p/19341851
  -v /etc/ascend_install.info:/etc/ascend_install.info \ ...swr.cn-north-4.myhuaweicloud.com/ddn-k8s/quay.io/ascend/vllm-ascend:v0.9.2rc1-linuxarm64 \ vllm serve /model/QwQ-32B --max
- [Bug]: · Issue #780 · vllm-project/vllm-ascend
  https://github.com/vllm-project/vllm-ascend/issues/780
  ERROR 05-07 05:58:46 core.py:291]     maybe_offload_to_cpu(layer_fn(prefix=f"{prefix}.{idx}")) ERROR 05-07 05:58:46 core.py:291]   File "/home/xxx/code/vllm-ascend/vllm_ascend/mode


===== pc-ascend-910b :: prefix caching bug wrong output vllm Ascend 910B =====
credits: 3 | total: 38
- [BugFix] Address PrefillCacheHit state to fix prefix cache accuracy bug
  https://github.com/vllm-project/vllm-ascend/commit/f286265791cc6a770ce07a48daf6dab096c0cc3c
  Signed-off-by: whx-sjtu <2952154980@qq.com> "Unexpected path reached, AscendMLAImpl should only have PrefillNoCache, ChunkedPrefill and SpecDecoding scenario in forward prefill, pl
- Release note
  https://docs.vllm.ai/projects/ascend/en/stable/user_guide/release_notes.html
  https://github.com/vllm-project/vllm-ascend/compare/v0.9.0rc2…v0.9.1rc1 v0.9.0rc2 - 2025.06.10# This release contains some quick fixes for v0.9.0rc1. Please use this release instea
- Optimizing Qwen3-8B Throughput on ASCEND 910B NPUs
  https://docs.gpustack.ai/latest/performance-lab/qwen3-8b/910b/
  Ascend **910**B NPUs ... - vLLM-Ascend: v0.9.1 ... - Random dataset with varying sequence lengths:- Very long prompt: 32000 input tokens, 100 output tokens ... - Medium prompt: 200
- 什么是Prefix Caching
  https://www.huaweicloud.com/guide/productsdesc-bms_5035177d257eea09cc3071011b263843support0
  Ascend vllm提供prefix caching关键特性能力，能够显著降低长system prompt和多轮对话场景首token时延，提升用户体验。 其优势主要包括：
- vllm 调优参数（2）--enable-prefix-caching
  https://www.cnblogs.com/aibi1/p/19506752
  当两个请求在 token 序列层面 存在完全一致的前缀时，vLLM 会复用该前缀对应的 KV Cache，跳过这部分 token 的 Prefill 计算。 关键点只有一个： ...二、Prefix Caching 在 vLLM 中到底做了什么 1️⃣ 没开 Prefix Caching（你现在的状态） 每个请求： [ token1, token2, tok
- 使用vLLM Ascend进行Qwen3.5模型的推理
  https://www.hiascend.com/dev/forum/thread-02141209111413478304-1-1.html
  1、安装vLLM Ascend 目前可用的版本是vllm-ascend==0.17.0rc1，可正常推理Qwen3.5 参考：https://docs.vllm.ai/projects/ascend/en/latest/installation.html 2、下载权重 **910**b单机8卡可正常推理 https://www.modelscope.cn/m
- LLM Agents on Ascend 910B
  https://www.secondstate.io/articles/llm-agents-on-ascend/#%3A~%3Atext%3DThe%20Ascend%20910B%20is%20a%2Cinterested%20in%20its%20inference%20performance.
  The Ascend **910**B is a popular alternative to the Nvidia H100 in China...Recently, Huawei generously donated 5 bare metal servers with 8x Ascend **910**B each to support the GOSI
- vllm [Bug]: enable_prefix_caching 导致持续的非法内存访问错误
  https://www.null123.com/question/detail-2897289.html
  Flags:                              fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr sse sse2 ht syscall nx mmxext fxsr_opt pdpe1gb rdtscp l
- vllm-project,vllm
  https://git.chanpinqingbaoju.com/vllm-project/vllm/issues/2729
  use the latest version of vllm, it says V100 is not supported...but when setting the prefix_pos<=15, it's running from vllm...use the latest version of vllm, it says V100 is not su
- Ascend samples does not compile for 910B chip
  https://gitee.com/ascend/samples/issues/I8PPPD
  Ascend / samples 代码 Issues 49 Pull Requests 91 Wiki 统计 流水线 服务 JavaDoc PHPDoc 质量分析 ...Ascend samples does not compile for **910**B chip DONE ...2023-12-19 16:48

DONE
