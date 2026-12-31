# SparkACEHarness community cases

Browse the case folders for workflows that use SparkACEHarness and local Spark-X2.6 inference to produce a result someone can verify.

## Submit a case

1. Run a real task through SparkACEHarness with a local official Spark-X2.6 model or a derivative. Record the exact Harness release or commit, actual Hugging Face model ID, full model revision, runtime, device and settings. For a derivative, record its Spark-X2.6 base.
2. Publish the full case in the Hugging Face Discussions of the exact model you ran. Include a video or illustrated walkthrough that follows the input, local model output, Harness action, final artifact and how you checked it.
3. Copy [TEMPLATE](TEMPLATE/) to `cases/<case-id>/`. Use lowercase letters, numbers and hyphens for the case ID. Complete both `case.json` and `README.md`. The Discussion link must match the model in `case.json`. Include representative raw output, reproducible commands, at least one observed limitation, and sample size and method for any measured results.
4. Remove credentials and private data. Include only files you have permission to share. Link to the model revision for weights. Before opening a PR, run `python scripts/validate_cases.py` from the repository root and follow the [contribution guide](../CONTRIBUTING.md).
5. Open a PR titled `[case] <case-id> - <one-line result>`. Include the Discussion link. For a challenge case, add the registration comment and `Ref #<challenge-number>`. Maintainers review the public links, the evidence of local inference and Harness execution, the artifact check and the submission's licensing.

CI checks structure, model and Discussion URL consistency, and blocked model-weight file formats. Reviewers open the linked material and assess the evidence and reproducibility.

## HER Hack-Astron bounties

- **Propose:** Use the [challenge proposal form](https://github.com/XHToken/spark-ace-harness/issues/new?template=her-hack-astron.yml) to describe a task, acceptance criteria, UTC schedule and any sponsor-approved reward.
- **Open:** Maintainers confirm the challenge number and publish the official issue with the registration instructions, deadlines, eligibility, judging criteria, prizes and organizer contact. The official issue is the source for each challenge's terms.
- **Enter:** Follow the official issue. For [HER Hack-Astron #10](https://github.com/XHToken/spark-ace-harness/issues/7), publish on the model's Discussions and register the direct link in a comment on that issue by the published deadline. A case PR is the gallery submission step.
- **Review and award:** Judges assess eligible entries using the official criteria. Maintainers announce results on the challenge issue. Winners arrange collection privately through the organizer contact. Keep payment and personal information out of Issues, Discussions and PRs.

## 案例收录与悬赏

先用 SparkACEHarness 和本地 Spark-X2.6 官方或衍生模型跑通一个真实任务，把视频或图文演示发到实际运行模型的 Hugging Face Discussions。复制 [案例模板](TEMPLATE/) 到 `cases/<case-id>/`，填写模型仓、完整 revision、Harness 版本、复现命令、原始输出、产物核对方式与实测局限。清理凭证和私有数据，写明素材授权，权重通过已固定 revision 的模型仓获取。

在仓库根目录运行 `python scripts/validate_cases.py`，再提交标题为 `[case] <case-id> - <一句话结果>` 的 PR，附 Discussion 直达链接。挑战赛案例还需附登记留言，使用 `Ref #<活动编号>` 关联活动。

出题可使用 [HER Hack-Astron 提案表单](https://github.com/XHToken/spark-ace-harness/issues/new?template=her-hack-astron.yml)。维护者确认赛程、报名、评审、奖项后公布正式 Issue。[第 10 期挑战赛](https://github.com/XHToken/spark-ace-harness/issues/7) 按原帖完成 HF 发布和 Issue 留言登记，案例 PR 用于仓库收录。赛果在正式 Issue 公布，获奖者按公布的联系方式私下领奖。
