from pathlib import Path
from statistics import mean, pstdev

from src.evaluation.eval_report import EvalReport
from src.serialization.result_serialization import EvalSerialization, ModelSource

def calc_mean_and_stdev(eval_reports: list[EvalReport]) -> tuple[EvalReport, EvalReport]:
    '''Calculates the mean and population standard deviation for a list of EvalReports. The calculations
    are performed for the overall-values and each relationship value separately. For some evaluation techniques
    some values could be None. These are ignored. If there are only None values for the overall values or the
    relationship values the corresponding mean and standard deviation values will be None.

    Args:
        eval_reports (list[EvalReport]):    a list of EvalReports containing evaluation results for the same
                                            evaluation technique. In addition the relationships in all EvalReports
                                            should be the same.
    Returns:
        tuple[EvalReport, EvalReport]:  two EvalReports. The first one contains the mean values, the second one
                                        contains the population standard deviation values.
    '''
    if len(eval_reports) < 1:
        raise ValueError('No EvalReports to calculate mean and standard deviation for')
    if len({eval_report.eval_name for eval_report in eval_reports}) > 1:
        raise ValueError('Input evaluations did not use the same evaluation techniques')
    if len({frozenset(eval_report.relationships.keys()) for eval_report in eval_reports}) > 1:
        raise ValueError('Input evaluations are for different kinds of relationships')

    # creating lists for overall values and relationships values
    overall_list = []
    relationship_dict: dict[str, list[float]] = {rel:[] for rel in eval_reports[0].relationships.keys()}
    for eval_report in eval_reports:
        if eval_report.overall is not None:
            overall_list.append(eval_report.overall)
        for rel, value in eval_report.relationships.items():
            if value is not None:
                relationship_dict[rel].append(value)

    # calculating mean using lists created above
    if len(overall_list) > 0:
        overall_mean = mean(overall_list)
    else:
        overall_mean = None
    relationship_mean = {rel:mean(value_list) if len(value_list) > 0 else None for rel, value_list in relationship_dict.items()}
    mean_values = EvalReport(eval_name=eval_reports[0].eval_name, overall=overall_mean, relationships=relationship_mean)

    # calculating standard deviation using lists and mean values created above
    # not sure if we should use pstdev() or stdev()
    if len(overall_list) > 0:
        overall_stdev = pstdev(overall_list,overall_mean)
    else:
        overall_stdev = None
    relationship_stdev = {rel:pstdev(value_list, relationship_mean[rel]) if len(value_list) > 0 else None for rel, value_list in relationship_dict.items()}
    stdev_values = EvalReport(eval_name=eval_reports[0].eval_name, overall=overall_stdev, relationships=relationship_stdev)

    return (mean_values,stdev_values)


def mean_and_stdev(
        eval_reports: list[EvalReport],
        source_name1: str,
        prompt_type1: str,
        source_name2: str,
        prompt_type2: str,
        save_dir: Path,
        save_file_name: str
) -> None:
    '''Calculates the mean and standard deviation over the values in the provided EvalReports. Saves the results
    as an EvalSerialization in the provided directory under the provided file-name.

    Args:
        eval_reports (list[EvalReport]):    a list of EvalReports containing evaluation results for the same
                                            evaluation technique. In addition the relationships in all EvalReports
                                            should be the same. These evaluation results will be used to calculate
                                            mean and standard deviation.
        source_name1 (str):                 name of the source of the first part from the original data. This could be
                                            'ground_truth' or the name of an llm for example.
        prompt_type1 (str):                 name of the prompt used to elicitate the first part of the original data.
                                            This could be the empty string if the data did not originate from an llm
                                            (e.g. because it is ground truth data).
        source_name2 (str):                 name of the source of the second part from the original data. This could be
                                            'ground_truth' or the name of an llm for example.
        prompt_type2 (str):                 name of the prompt used to elicitate the second part of the original data.
                                            This could be the empty string if the data did not originate from an llm
                                            (e.g. because it is ground truth data).
        save_dir (Path):                    the directory to save the resulting mean and standard deviation values to
        save_file_name (str):               name of the file to save the mean and standard deviation values to. This
                                            should be a json-file. If the provided string does not end with '.json' it
                                            will be added. If the provided string contains a different ending it will be
                                            replaced with '.json'.
    '''
    mean, deviation = calc_mean_and_stdev(eval_reports)
    source1 = ModelSource(source_name=source_name1, prompt_type=prompt_type1)
    source2 = ModelSource(source_name=source_name2, prompt_type=prompt_type2)
    seria = EvalSerialization(model_source1=source1,
                              model_source2=source2,
                              std_dev=deviation,
                              mean=mean,
                              pop=len(eval_reports))
    # removing any file-ending and replacing it with .json
    save_file_name = save_file_name.rsplit('.', maxsplit=1)[0] + '.json'
    saving_path = save_dir / save_file_name
    seria.save(str(saving_path))
