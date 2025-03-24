import json
import argparse
from sklearn.metrics import f1_score
from tqdm import tqdm

# Function to calculate F1 score for a given prediction and ground truth
def calculate_f1(gt_list, pred_list):
    correct = 0
    pred_list_copy = pred_list.copy()
    for gt in gt_list:
        for idx, pred in enumerate(pred_list_copy):
            if gt == pred:
                correct += 1
                del pred_list_copy[idx]
                break
    precision = correct / len(pred_list) if len(pred_list) > 0 else 0
    recall = correct / len(gt_list) if len(gt_list) > 0 else 0
    if precision + recall == 0:
        return 0
    return 2 * (precision * recall) / (precision + recall)


# Function to calculate Function Name Correctness
def calculate_func_name_correct(gt_calls, pred_calls):
    gt_func_names = set([call['name'] for call in gt_calls])
    pred_func_names = set([call['name'] for call in pred_calls])
    
    correct_func_names = gt_func_names.intersection(pred_func_names)
    func_name_correct = len(correct_func_names) / len(gt_func_names) if len(gt_func_names) > 0 else 0
    
    return func_name_correct


# Function to calculate Argument Completeness Score (ACS) as F1 score of arguments
def calculate_acs(gt_args, pred_args):
    gt_arg_set = set(gt_args.keys())
    pred_arg_set = set(pred_args.keys())
    
    # Calculate precision and recall based on argument names
    correct_args = gt_arg_set.intersection(pred_arg_set)
    precision = len(correct_args) / len(pred_arg_set) if len(pred_arg_set) > 0 else 0
    recall = len(correct_args) / len(gt_arg_set) if len(gt_arg_set) > 0 else 0
    
    if precision + recall == 0:
        acs = 0
    else:
        acs = 2 * (precision * recall) / (precision + recall)
    
    return acs, correct_args

# Function to calculate Argument Value Correctness (AVC)
def calculate_avc(gt_args, pred_args, correct_args):
    correct_arg_values = sum(1 for arg in correct_args if gt_args[arg] == pred_args[arg])
    avc = correct_arg_values / len(gt_args) if len(gt_args) > 0 else 0
    return avc

# Function to calculate Function Name Correctness
def calculate_func_name_correct(gt_calls, pred_calls):
    gt_func_names = set([call['name'] for call in gt_calls])
    pred_func_names = set([call['name'] for call in pred_calls])
    
    correct_func_names = gt_func_names.intersection(pred_func_names)
    func_name_correct = len(correct_func_names) / len(gt_func_names) if len(gt_func_names) > 0 else 0
    
    return func_name_correct

parser = argparse.ArgumentParser(prog='Evaluate', description="Evaluate the outputs of a model")
parser.add_argument('--test_output_file', type=str, required=True, help='file for llm test outputs')
parser.add_argument('--output_dir', type=str, required=True, help='directory to save outputs')
parser.add_argument('--extraclean', action="store_true", help='whether to use extra cleaning for model specific outputs')
parser.add_argument('--test', action="store_true", help='specifies if this is a test run, writes to file named test')

args = parser.parse_args()

with open(args.test_output_file, 'r') as f:
    inf_data = json.load(f)

# Initialize metrics
json_correct = 0
exact_match = 0
task_f1 = 0
function_selection_correct = 0
acs_total = 0
avc_total = 0



for dp in tqdm(inf_data, desc="Evaluating"):
    verd = clean(dp, args.extraclean)
    if  verd == -1:
        continue
    else:
        try:
            # unescaped_str = dp['response'].replace('\\"', '"').replace('\\n', '\n')
            # try:
            #     pred = json.loads(unescaped_str)["tool_calls"]
            # except:
            #     unescaped_str = '{' + unescaped_str + '}'
            #     pred = json.loads(unescaped_str)["tool_calls"]

            pred = verd

            
            gt = dp['ground_truth']  # Assuming ground truth is available in each data point
            json_correct += 1
            
            # Calculate F1 score for task accuracy
            f1 = calculate_f1(gt, pred)
            exact_match += 1 if f1 == 1 else 0
            task_f1 += f1
            
            # Calculate function selection correctness (function names match irrespective of order)
            func_name_correct = calculate_func_name_correct(gt, pred)
            function_selection_correct += func_name_correct
            
            # Calculate ACS and AVC
            acs = 0
            avc = 0
            for gt_call in gt:
                max_acs = 0
                max_avc = 0
                for pred_call in pred:
                    if gt_call['name'] == pred_call['name']:
                        current_acs, correct_args = calculate_acs(gt_call['arguments'], pred_call['arguments'])
                        current_avc = calculate_avc(gt_call['arguments'], pred_call['arguments'], correct_args)
                        if current_acs > max_acs:
                            max_acs = current_acs
                        if current_avc > max_avc:
                            max_avc = current_avc
                acs += max_acs
                avc += max_avc
            
            acs_total += acs / len(gt) if len(gt) > 0 else 0
            avc_total += avc / len(gt) if len(gt) > 0 else 0

            dp['exact_match'] = 1 if f1 == 1 else 0
            dp['task_f1'] = f1
            dp['function_selection_performance'] = func_name_correct
            dp['argument_completeness_score'] = acs/len(gt) if len(gt) > 0 else 0
            dp['argument_value_correctness'] = avc/len(gt) if len(gt) > 0 else 0
            
        except Exception as e:
            # print("Error in data point:", e)
            continue

# Calculate final averaged metrics
total_data_points = len(inf_data)
json_correct /= total_data_points
exact_match /= total_data_points
task_f1 /= total_data_points
function_selection_correct /= total_data_points
acs_total /= total_data_points
avc_total /= total_data_points

# Save the results
results = {
    "json_correct": json_correct,
    "exact_match": exact_match,
    "task_f1": task_f1,
    "function_selection_performance": function_selection_correct,
    "argument_completeness_score": acs_total,
    "argument_value_correctness": avc_total
}

cleen = ""
if args.extraclean:
    cleen = "_cleaned"

test = ""
if args.test:
    test = "TEST"

output_file = f"{args.output_dir}/{test}{args.test_output_file.split('/')[-1].split('.')[0]}{cleen}_evaluation_results.json"
with open(output_file, 'w') as f:
    json.dump(results, f, indent=4)

granular_output_file = f"{args.output_dir}/{test}{args.test_output_file.split('/')[-1].split('.')[0]}{cleen}_Granularevaluation_results.json"
with open(granular_output_file, 'w') as f:
    json.dump(inf_data, f, indent=4)

print("Evaluation complete. Results saved to", output_file)
print("Granular results saved to", granular_output_file)
