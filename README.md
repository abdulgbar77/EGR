# Errors-Guided Reasoning: Enhanced Framework for Mathematical Reasoning and Multi-Incorrect Feedback in LLMs




📷 This is the code repository for the paper:  Errors-Guided Reasoning: Enhanced Framework for Mathematical Reasoning
 and Multi-Incorrect Feedback in LLMs. .

<div>
<img src="./img/model.png" width="100%">
</div>

The overall workflow of EGR, which consist of Planning and Solving, **Multi-Perspective Verification**, and **Errors-Guided Reasoning**.

## Preparation steps: environment installation
(1) Environment installation command:
```python
pip install -r requirements.txt
```
---
(2) Please fill in the API information in the file: `src/brain.py`.
```python
openai.api_base = ""
KEY_GROUP = {'a': [""]}
```


## 💻 Stage 1: Perform EGR Reasoning.
(1) Please fill in the name of the dataset to be reasoned and the name of the model to be used in the file: `scripts/run_reasoning.sh`.

```python
DATASET='dataset_name'
MODEL='model_name'
```

where  [dataset_name] in ['gsm', 'gsmhard', 'algebra', 'addsub', 'singleop', 'svamp'].

---

(2) Run the following code to start using the EGR framework for reasoning.

```python
bash scripts/run_reasoning.sh
```

## 💻 Stage 2: Verification of EGR reasoning results.
(1) Please fill in the name of the dataset to be validated in the file: `scripts/eval.sh`.

```python
DATASET='dataset_name'
```

---

(2) Run the following code to obtain the result of EGR reasoning.

```python
bash src/eval.sh
```



## 💯 Model Performance
<div>
<img src="./img/Results.png" width="100%">
</div>





