## Git 提交信息规范

Conventional Commits：`<type>(<scope>): <description>`

- `type` 必填且小写：feat / fix / refactor / docs / style / perf / test / chore / ci / build / revert。
- `scope` 用稳定模块名，无法判断时省略；`description` 中文、简洁、无结尾标点、≤30 字。
- 不编造改动、原因、性能数据或测试结果；默认单条标题，破坏性变更才加正文或 footer。
- 破坏性变更：`feat(api)!:` + `BREAKING CHANGE:` 说明。

AI 生成提交信息时：只输出一条可直接使用的标题，不用代码块或解释；type/scope 按实际改动选择，不得虚构。
