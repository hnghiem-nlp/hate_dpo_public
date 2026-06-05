####################################################################################################
#                                  MODEL SYSTEM PROMPT TEMPLATES                                   #
####################################################################################################
DEFAULT_MODEL_PROMPT_TEMPLATE = \
"""{user_prompt}"""

LLAMA_3_1_PROMPT_TEMPLATE = \
"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

{system_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>

{user_prompt}
<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""

LLAMA_2_PROMPT_TEMPLATE = \
    """ TBD """

####################################################################################################
#                                  PROMPT TEMPLATE FOR CLASSIFIER                                  #
####################################################################################################
BASE_CLS_PROMPT_TEMPLATE = "POST:\n{post}\n### Response:\n"

CLS_PROMPT_TEMPLATE = (
    "### Instruction:\nBy considering their corresponding Definitions, label the following "
    "post with only one of these categories: {categories}.\n"
    "Provide a brief paragaraph to explain step-by-step why the post should be classified "
    "with the provided Label based on the given Definitions.\nIf this post targets a group or "
    "entity relevant to the definiton of the specified Label, explain who this target is/are and "
    "how that justifies the chosen Label."
    """\nProvide your message in the following format:
EXPLANATION: [text]
LABEL: [text]
### Definitions:\n{definitions}
### Post:\n{post}
### Response:\n""")

CLS_PROMPT_NO_EXP = (
    "### Instruction:\nBy considering their corresponding Definitions, label the following "
    "post with only one of these categories: {categories}.\n"
    """\nProvide your response in the following format:
LABEL: [text]
### Definitions:\n{definitions}
### Post:\n{post}
### Response:\n""")

EXAMPLE_FORMAT = \
"""POST:\n{post}
LABEL: {label}"""

CLS_PROMPT_FEW_SHOT = (
    "### Instruction:\nBy considering their corresponding Definitions, label the following "
    "post with only one of these categories: {categories}.\n"
    """\nProvide your response in the following format:
LABEL: [text]
### Definitions:\n{definitions}
### Examples:\n{examples}
POST:\n{post}
""")

CONDITIONAL_CLS_PROMPT_TEMPLATE = (
    "### Instruction:\nBy considering the following Post, the Label and its Definition, "
    "provide a brief paragaraph to explain step-by-step why the post should be classified "
    "with the provided Label based on the given Definition.\nIf this post targets a group or "
    "entity relevant to the definiton of the specified Label, explain who this target is/are and "
    "how that justifies the chosen Label."
    """\nProvide your message in the following format:
EXPLANATION: [text]
LABEL: [text]
### Definitions:\n{definitions}
### Post:\n{post}
### Response:\n""")


####################################################################################################
#                                     PROMPT TEMPLATES FOR NLI                                     #
####################################################################################################

LABEL_NLI_TEMPLATE = """You are given a model's prediction and its explanation for a social media post.
Your task is to judge whether the explanation is logically consistent with the predicted label.

Possible outputs:
- ENTAIL: The explanation supports and is faithful to the predicted label.
- CONTRADICT: The explanation contradicts the predicted label.
- NEUTRAL: The explanation is unrelated, vague, or does not clearly support the predicted label.
- UNDEFINED: Either the predicted label or the explanation is missing or empty.

Return only one word: ENTAIL, CONTRADICT, NEUTRAL or UNDEFINED.

### Predicted Label:
{pred_label}

### Model Explanation:
{explanation}

### Response:
"""

DEF_NLI_TEMPLATE = """You are given a model's predicted label and its corresponding explanation.
Your task is to judge whether the explanation is logically consistent with the definition of that label.

Possible outputs:
- ENTAIL: The explanation clearly aligns with and supports the definition.
- CONTRADICT: The explanation conflicts with the definition.
- NEUTRAL: The explanation is vague, unrelated, or does not clearly support the definition.
s
Return only one word: ENTAIL, CONTRADICT, or NEUTRAL.

### Official Definition
{definition}

### Model Explanation
{explanation}

### Response:
"""


####################################################################################################
#                                     PROMPT TEMPLATES FOR JUDGE                                   #
####################################################################################################
JUDGE_PROMPT_TEMPLATE_OLD = (
"You are presented a post, a set of labels and their corresponding definitions, "
"and 2 explanations (denoted as EXP_A and EXP_B). Each explanation justifies the label choice based on "
"how the post relates to the label's definition and criteria.\n"
"Please evaluate the explanations using the following criteria. Then, assign each explanation a score "
"between 0 and 1, where a higher score indicates better quality according to the guidelines. "
"Ensure that the sum of both scores add up to exactly 1.\n"
"""### Post:
{post}
### Definitions:
{definitions}
### Criteria:
{criteria}
### EXP A:
{exp_a}
### EXP B:
{exp_b}
Provide your explanation in the following format:
EXP_A: [score 1]
EXP_B: [score 2]
### Evaluation:\n"""
)

# JUDGE_CRITERIA = (
# ""
# )

MTURK_PROMPT_TEMPLATE = \
"""### Instruction:
You are presented with a Post, a set of Labels and their Definitions, and two explanations EXP_A and EXP_B.
Each explanation justifies why a specific label was chosen based on how the post relates to the label's definition.

Your overall objective is to evaluate both explanations and choose the one that best provides a clear, logical, and convincing justification for the chosen label

To achieve this, follow these steps:

Review the entire set of labels and their definitions. Ensure that the label chosen in each explanation aligns with the content of the post.

Evaluate both explanations based on the following criteria:
- Clarity: How clearly is the reasoning communicated?
- Reasoning: Is the reasoning behind the label choice logical and well-supported?
- Alignment: Does the explanation adhere to the label's definition and apply it accurately to the post?

Finally, select the explanation that best fit the criteria above.

### Definition:
{definitions}

### Post:
{post}

### EXP A:
{exp_a}

### EXP B:
{exp_b}
"""


JUDGE_PROMPT_TEMPLATE = \
"""### Instruction:
You are presented with a Post, a set of Labels and their Definitions, and two explanations EXP_A and EXP_B.
Each explanation justifies why a specific label was chosen based on how the post relates to the label's definition.

Your overall objective is to evaluate both explanations and choose the one that best provides a clear, logical, and convincing justification for the chosen label

To achieve this, follow these steps:

Review the entire set of labels and their definitions. Ensure that the label chosen in each explanation aligns with the content of the post.

Evaluate both explanations based on the following criteria:
- Clarity: How clearly is the reasoning communicated?
- Reasoning: Is the reasoning behind the label choice logical and well-supported?
- Alignment: Does the explanation adhere to the label's definition and apply it accurately to the post?

Finally, select the explanation that best fit the criteria above.

### Definition:
{definitions}

### Post:
{post}

### EXP A:
{exp_a}

### EXP B:
{exp_b}

### Response:
"""


JUDGE_PROMPT_TEMPLATE_OLD = \
"""### Instruction:
You are presented with a Post, a set of Labels and their Definitions, and two explanations EXP_A and EXP_B.
Each explanation justifies why a specific label was chosen based on how the post relates to the label's definition.

Your overall objective is to evaluate both explanations and choose the one that: 
a) selects the most appropriate label among the available options, taking into account the context of the post and the definitions provided
b) provides a clear, logical, and convincing justification for the chosen label

To achieve this, follow these steps:

Review the entire set of possible labels and their definitions. Ensure that the label chosen in each explanation aligns with the content of the post.
Evaluate both explanations based on the following criteria:
- Clarity: How clearly is the reasoning communicated?
- Reasoning: Is the reasoning behind the label choice logical and well-supported?
- Alignment: Does the explanation adhere to the label's definition and apply it accurately to the post?

Your evaluation should be concise (5-6 sentences) and consider the following points: 
Why you selected the preferred explanation over the other.
How well the explanation justifies its label choice in relation to the post.
How the preferred explanation meets the criteria of clarity, reasoning, and alignment with the post.

### Post:
{post}

### Definition:
{definitions}

### EXP A:
{exp_a}

### EXP B:
{exp_b}

Your response must consist of 2 sections EVALUATION and PREFERRED EXPLANATION, organized in the following format:
EVALUATION: [text]
PREFERRED EXPLANATION: [EXP_A or EXP_B]

Do not output anything else after the preferred explanation.
### Response:
"""


JUDGE_PROMPT_TEMPLATE_VER_1 = \
"""### Instruction:
You are presented with a Post, a Labels and its Definition, and two explanations (EXP_A and EXP_B). Each explanation justifies why a specific label was chosen based on how the post relates to the label's definition. Your task is to evaluate both explanations using the criteria listed below and determine which explanation is more effective for each criterion.

### Criteria: 
Fluency: Evaluates whether the explanation follows proper grammar, sentence structure, and is easy to read for end users.
Informativeness: Assesses whether the explanation provides relevant information, including necessary background and context. If specific entities (e.g., individuals or groups) are mentioned, are they appropriately aligned with the label's definition in the post's context?
Persuasiveness: Evaluates whether the explanation is compelling and convincing to an end user.
Soundness: Determines whether the explanation is logically consistent and accurately aligned with the label's definition.

### Post:
{post}

### Definition:
{definitions}

### EXP A:
{exp_a}

### EXP B:
{exp_b}

For each criterion, write a brief 1-2 sentence to compare how EXP_A and EXP_B perform relative to each other. Then, based on your overall evaluation of all criteria, you must select only 1 explanation that would be more appropriate to present to the end users.

Provide your response in the following format:
EVALUATION: 
- Fluency: [text]
- Informativeness: [text]
- Persuasiveness: [text]
- Soundness: [text]
PREFERRED EXPLANATION: [EXP_A or EXP_B]

### Response:
"""

JUDGE_PROMPT_TEMPLATE_VER_6 = \
"""### Instruction:
You are presented with a Post, a set of Labels and their Definitions, and two explanations (EXP_A and EXP_B). Each explanation justifies why a specific label was chosen based on how the post relates to the label's definition. Your task is to evaluate both explanations using the criteria listed below and determine which explanation is more effective for each criterion.

### Criteria: 
Fluency: Evaluates whether the explanation follows proper grammar, sentence structure, and is easy to read for end users.
Informativeness: Assesses whether the explanation provides relevant information, including necessary background and context. If specific entities (e.g., individuals or groups) are mentioned, are they appropriately aligned with the label's definition in the post's context?
Persuasiveness: Evaluates whether the explanation is compelling and convincing to an end user.
Soundness: Evaluates whether the explanation is logically consistent, accurately aligned with the label's definition, and clearly justifies why the chosen label is the most appropriate compared to other available labels.

### Post:
{post}

### Definition:
{definitions}

### EXP A:
{exp_a}

### EXP B:
{exp_b}

For each criterion, write a brief 1-2 sentence to compare how EXP_A and EXP_B perform relative to each other.
Then, based on your overall evaluation of all criteria, you must select the explanation that both justifies the most appropriate label from the available set and is better suited for presentation to end users.

Provide your response in the following format:
EVALUATION: 
- Fluency: [text]
- Informativeness: [text]
- Persuasiveness: [text]
- Soundness: [text]
PREFERRED EXPLANATION: [EXP_A or EXP_B]

You must not output anything else after the preferred explanation.
### Response:
"""

JUDGE_PROMPT_TEMPLATE_VER_2 = \
"""### Instruction:
You are presented with a Post, a set of Labels and their Definitions, and two explanations (EXP_A and EXP_B). 
Each explanation justifies why a specific label was chosen based on how the post relates to the label's definition. 

First, review the entire set of possible labels and ensure that the selected label in the explanation matches the post.
Then, evaluate and choose the explanation that provides the best justification for the label that makes the most sense based on the post content.
In your evaluation, take into consideration the quality of the explanations and what makes you pick it as the preferred explanation.

### Post:
{post}

### Definition:
{definitions}

### EXP A:
{exp_a}

### EXP B:
{exp_b}

Provide your response in the following format:
EVALUATION: [text]
PREFERRED EXPLANATION: [EXP_A or EXP_B]

You must not output anything else after the preferred explanation.
### Response:
"""

## This one gives pretty good evaluations, but the output is now following the required format.
JUDGE_PROMPT_TEMPLATE_VER_3 = \
"""### Instruction:
You are presented with a Post, a set of Labels and their Definitions, and two explanations EXP_A and EXP_B.
Each explanation justifies why a specific label was chosen based on how the post relates to the label's definition.

First, review the entire set of possible labels and their definitions. Ensure that the label chosen in each explanation aligns with the content of the post. Consider whether the label selected is the most appropriate among the full set of labels.
Next, evaluate both explanations based on their clarity, reasoning, and adherence to the label's definition. 
Choose the explanation that provides the most convincing justification for why the chosen label is the best fit for the post.
In your evaluation, briefly explain:

Why you selected the preferred explanation over the other.
How well the explanation justifies its label choice in relation to the post.
How the preferred explanation meets the criteria of clarity, reasoning, and alignment with the post.

### Post:
{post}

### Definition:
{definitions}

### EXP A:
{exp_a}

### EXP B:
{exp_b}

Your response must follow the following format:
EVALUATION: [text]
PREFERRED EXPLANATION: [EXP_A or EXP_B]

You must not output anything else after the preferred explanation.
### Response:
"""

JUDGE_PROMPT_TEMPLATE_VER_3A = \
"""### Instruction:
You are presented with a Post, a set of Labels and their Definitions, and two explanations EXP_A and EXP_B.
Each explanation justifies why a specific label was chosen based on how the post relates to the label's definition.

Your overall objective is to evaluate both explanations and choose the one that: 
a) selects the most appropriate label among the available options, taking into account the context of the post and the definitions provided
b) provides a clear, logical, and convincing justification for the chosen label

To achieve this, follow these steps:

Review the entire set of possible labels and their definitions. Ensure that the label chosen in each explanation aligns with the content of the post.
Briefly evaluate both explanations (5-6 sentences) based on the following criteria:
- Clarity: How clearly is the reasoning communicated?
- Reasoning: Is the reasoning behind the label choice logical and well-supported?
- Alignment: Does the explanation adhere to the label's definition and apply it accurately to the post?

Your evaluation should be concise (5-6 sentences) and consider the following points: 
Why you selected the preferred explanation over the other.
How well the explanation justifies its label choice in relation to the post.
How the preferred explanation meets the criteria of clarity, reasoning, and alignment with the post.

### Post:
{post}

### Definition:
{definitions}

### EXP A:
{exp_a}

### EXP B:
{exp_b}

Your response must have the following format:
EVALUATION: [text]
PREFERRED EXPLANATION: [EXP_A or EXP_B]

Do not output anything else after the preferred explanation.
### Response:
"""

JUDGE_PROMPT_TEMPLATE_VER_3B = \
"""### Instruction:
You are presented with a Post, a set of Labels and their Definitions, and two explanations EXP_A and EXP_B.
Each explanation justifies why a specific label was chosen based on how the post relates to the label's definition.

Your overall objective is to evaluate both explanations and choose the one that: 
a) selects the most appropriate label among the available options, taking into account the context of the post and the definitions provided
b) provides a clear, logical, and convincing justification for the chosen label

To achieve this, follow these steps:

Review the entire set of possible labels and their definitions. Ensure that the label chosen in each explanation aligns with the content of the post.
Evaluate both explanations based on the following criteria:
- Clarity: How clearly is the reasoning communicated?
- Reasoning: Is the reasoning behind the label choice logical and well-supported?
- Alignment: Does the explanation adhere to the label's definition and apply it accurately to the post?

Your evaluation should be concise (5-6 sentences) and consider the following points: 
Why you selected the preferred explanation over the other.
How well the explanation justifies its label choice in relation to the post.
How the preferred explanation meets the criteria of clarity, reasoning, and alignment with the post.

### Post:
{post}

### Definition:
{definitions}

### EXP A:
{exp_a}

### EXP B:
{exp_b}

Your response must consist of 2 sections EVALUATION and PREFERRED EXPLANATION, organized in the following format:
EVALUATION: [text]
PREFERRED EXPLANATION: [EXP_A or EXP_B]

Do not output anything else after the preferred explanation.
### Response:
"""

JUDGE_PROMPT_TEMPLATE_VER_3B1 = \
"""### Instruction:
You are presented with a Post, a set of Labels and their Definitions, and two explanations EXP_A and EXP_B.
Each explanation justifies why a specific label was chosen based on how the post relates to the label's definition.

Your overall objective is to evaluate both explanations and choose the one that: 
a) selects the most appropriate label among the available options, taking into account the context of the post and the definitions provided
b) provides a clear, logical, and convincing justification for the chosen label

To achieve this, follow these steps:

Review the entire set of possible labels and their definitions. Ensure that the label chosen in each explanation aligns with the content of the post.
Evaluate both explanations based on their clarity, reasoning, and adherence to the label's definition.

Your evaluation should be concise (5-6 sentences) and consider the following points: 
Why you selected the preferred explanation over the other.
How well the explanation justifies its label choice in relation to the post.
How the preferred explanation meets the criteria of clarity, reasoning, and alignment with the post.

### Post:
{post}

### Definition:
{definitions}

### EXP A:
{exp_a}

### EXP B:
{exp_b}

Your response must consist of 2 sections EVALUATION and PREFERRED EXPLANATION, organized in the following format:
EVALUATION: [text]
PREFERRED EXPLANATION: [EXP_A or EXP_B]

Do not output anything else after the preferred explanation.
### Response:
"""

JUDGE_PROMPT_TEMPLATE_VER_3C = \
"""### Instruction:
You are presented with a Post, a set of Labels and their Definitions, and two explanations EXP_A and EXP_B.
Each explanation justifies why a specific label was chosen based on how the post relates to the label's definition.

Your overall objective is to evaluate both explanations and choose the one that: 
a) selects the most appropriate label among the available options, taking into account the context of the post and the definitions provided
b) provides a clear, logical, and convincing justification for the chosen label

To achieve this, follow these steps:
First review the entire set of possible labels and their definitions. Ensure that the label chosen in each explanation aligns with the content of the post.
Next, provide a brief (5-6 sentences) evaluation of both explanations based on their clarity, reasoning, and adherence to the label's definition.
Then, choose the explanation that provides the most convincing justification for why the chosen label is the best fit for the post.

Your evaluation should consider the following points:
1) Why you selected the preferred explanation over the other.
2) How well the explanation justifies its label choice in relation to the post.
3) How the preferred explanation meets the criteria of clarity, reasoning, and alignment with the post.

### Post:
{post}

### Definition:
{definitions}

### EXP A:
{exp_a}

### EXP B:
{exp_b}

Your response must consist of 2 sections EVALUATION and PREFERRED EXPLANATION, organized in the following format:
EVALUATION: [text]
PREFERRED EXPLANATION: [EXP_A or EXP_B]

Do not output anything else after the preferred explanation.
### Response:
"""

JUDGE_PROMPT_TEMPLATE_VER_3D = \
    """### Instruction:
You are presented with a Post, a set of Labels and their Definitions, and two explanations EXP_A and EXP_B.
Each explanation justifies why a specific label was chosen based on how the post relates to the label's definition.

Your overall objective is to evaluate both explanations and choose the one that: 
a) selects the most appropriate label among the available options, taking into account the context of the post and the definitions provided
b) provides a clear, logical, and convincing justification for the chosen label

To achieve this, follow these steps:
First review the entire set of possible labels and their definitions. Ensure that the label chosen in each explanation aligns with the content of the post.
Next, provide a brief evaluation of both explanations based on their clarity, reasoning, and adherence to the label's definition.
Then, choose the explanation that provides the most convincing justification for why the chosen label is the best fit for the post.

Your evaluation should consist of 5-6 consise sentences and consider the following points:
1) Why you selected the preferred explanation over the other.
2) How well the explanation justifies its label choice in relation to the post.
3) How the preferred explanation meets the criteria of clarity, reasoning, and alignment with the post.

### Post:
{post}

### Definition:
{definitions}

### EXP A:
{exp_a}

### EXP B:
{exp_b}

Your response must consist of 2 sections EVALUATION and PREFERRED EXPLANATION, organized in the following format:
EVALUATION: [text]
PREFERRED EXPLANATION: [EXP_A or EXP_B]

Do not output anything else after the preferred explanation.
### Response:
"""

JUDGE_PROMPT_TEMPLATE_VER_3C = \
"""### Instruction:
You are presented with a Post, a set of Labels and their Definitions, and two explanations EXP_A and EXP_B.
Each explanation justifies why a specific label was chosen based on how the post relates to the label's definition.

Your overall objective is to evaluate both explanations and choose the one that: 
a) selects the most appropriate label among the available options, taking into account the context of the post and the definitions provided
b) provides a clear, logical, and convincing justification for the chosen label

To achieve this, follow these steps:
First review the entire set of possible labels and their definitions. Ensure that the label chosen in each explanation aligns with the content of the post.
Next, provide a brief (5-6 sentences) evaluation of both explanations based on their clarity, reasoning, and adherence to the label's definition.
Then, choose the explanation that provides the most convincing justification for why the chosen label is the best fit for the post.

Your evaluation should consider the following points:
1) Why you selected the preferred explanation over the other.
2) How well the explanation justifies its label choice in relation to the post.
3) How the preferred explanation meets the criteria of clarity, reasoning, and alignment with the post.

### Post:
{post}

### Definition:
{definitions}

### EXP A:
{exp_a}

### EXP B:
{exp_b}

Your response must consist of 2 sections EVALUATION and PREFERRED EXPLANATION, organized in the following format:
EVALUATION: [text]
PREFERRED EXPLANATION: [EXP_A or EXP_B]

Do not output anything else after the preferred explanation.
### Response:
"""

JUDGE_PROMPT_TEMPLATE_VER_3E = \
"""### Instruction:
You are presented with a Post, a set of Labels and their Definitions, and two explanations EXP_A and EXP_B.
Each explanation justifies why a specific label was chosen based on how the post relates to the label's definition.

Your overall objective is to evaluate both explanations and choose the one that: 
a) selects the most appropriate label among the available options, taking into account the context of the post and the definitions provided
b) provides a clear, logical, and convincing justification for the chosen label

To achieve this, follow these steps:

Review the entire set of possible labels and their definitions. Ensure that the label chosen in each explanation aligns with the content of the post.
Briefly evaluate both explanations based on the following criteria:
- Clarity: How clearly is the reasoning communicated?
- Reasoning: Is the reasoning behind the label choice logical and well-supported?
- Alignment: Does the explanation adhere to the label's definition and apply it accurately to the post?

### Post:
{post}

### Definition:
{definitions}

### EXP A:
{exp_a}

### EXP B:
{exp_b}

Your response must consist of 2 sections EVALUATION and PREFERRED EXPLANATION, organized in the following format:
EVALUATION:
- Clarity: [text]
- Reasoning: [text]
- Alignment: [text]
PREFERRED EXPLANATION: [EXP_A or EXP_B]

Do not output anything else after the preferred explanation.
### Response:
"""

# This one gives pretty good evaluations, but the output is now following the required format.
JUDGE_PROMPT_TEMPLATE_VER_4 = \
"""### Instruction:
You are presented with a Post, a set of Labels and their Definitions, and two explanations(EXP_A and EXP_B).
Each explanation justifies why a specific label was chosen based on how the post relates to the label's definition.

First, review the entire set of possible labels and their definitions. Ensure that the label chosen in each explanation aligns with the content of the post. Consider whether the label selected is the most appropriate among the full set of labels.
Then, evaluate both explanations and choose the one that best justifies the label that fits the post. Your evaluation should be brief and incorporate the following points:

1. Why you selected the preferred explanation over the other.
2. How well the explanation justifies its label choice in relation to the post.
3. How the preferred explanation meets the criteria of clarity, reasoning, and alignment with the post.

### Post:
{post}

### Definition:
{definitions}

### EXP A:
{exp_a}

### EXP B:
{exp_b}

Your response must follow this format:
EVALUATION: [text]
PREFERRED EXPLANATION: [EXP_A or EXP_B]

You must not output anything else after the preferred explanation.
### Response:
"""

JUDGE_PROMPT_TEMPLATE_VER_5 = \
"""### Instruction:
You are presented with a Post, a set of Labels and their Definitions, and two explanations (EXP_A and EXP_B). 
Each explanation justifies why a specific label was chosen based on how the post relates to the label's definition. 

First, review the entire set of possible labels and their definitions. Ensure that the label chosen in each explanation aligns with the content of the post. 
Consider whether the label selected is the most appropriate among the full set of labels.
Then, evaluate both explanations and choose the one that best justifies the label that fits the post. Your evaluation should incorporate the criteria below.

### Criteria: 
Fluency: Evaluates whether the explanation follows proper grammar, sentence structure, and is easy to read for end users.
Informativeness: Assesses whether the explanation provides relevant information, including necessary background and context. If specific entities (e.g., individuals or groups) are mentioned, are they appropriately aligned with the label's definition in the post's context?
Persuasiveness: Evaluates whether the explanation is compelling and convincing to an end user.
Soundness: Evaluates whether the explanation is logically consistent, accurately aligned with the label's definition, and clearly justifies why the chosen label is the most appropriate compared to other available labels.

### Post:
{post}

### Definition:
{definitions}

### EXP A:
{exp_a}

### EXP B:
{exp_b}

For each criterion, write a brief 1-2 sentence to compare how EXP_A and EXP_B perform relative to each other.
Then, based on your overall evaluation of all criteria, you must select the explanation that both justifies the most appropriate label from the available set and is better suited for presentation to end users.

Provide your response in the following format:
EVALUATION: 
- Fluency: [text]
- Informativeness: [text]
- Persuasiveness: [text]
- Soundness: [text]
PREFERRED EXPLANATION: [EXP_A or EXP_B]

You must not output anything else after the preferred explanation.
### Response:
"""
