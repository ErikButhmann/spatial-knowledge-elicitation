from pathlib import Path
from statistics import mean, stdev, median

from src.evaluation.eval_data_types import EvalReport
from src.evaluation.interfaces import ModelComparison
from src.serialization.result_serialization import EvalSerialization, ModelSource, TripleListSerialization
from src.triple_structure.interfaces import AbstractTriple


def divide(num:int|float, denom:int|float) -> float|None:
    '''Helper function that divides two values and returns None if division through zero occurs.

    Args:
        num (int):      numerator
        denom (int):    denominator

    Returns:
        (float | None): the quotient or None if division through zero occurs.
    '''
    try:
        return float(num/denom)
    except ZeroDivisionError:
        return None


def calc_statistics(eval_reports: list[EvalReport]) -> tuple[EvalReport, EvalReport, EvalReport, EvalReport]:
    '''Calculates the mean, median, and population standard deviation for a list of EvalReports. The calculations
    are performed for the overall-values and each relationship value separately. For some evaluation techniques
    some values could be None. These are ignored. If there are only None values for the overall values or the
    relationship values the corresponding mean and standard deviation values will be None. If there is only one
    not None value this is the mean and median and the standard deviation will be 0. This function also returns a
    count of the found None values.

    Args:
        eval_reports (list[EvalReport]):                            a list of EvalReports containing evaluation results for
                                                                    the same evaluation technique.
    Returns:
        (tuple[EvalReport, EvalReport, EvalReport, EvalReport]):    four EvalReports. The first one contains the mean values,
                                                                    the second one contains the population standard deviation
                                                                    values, the third one contains the median values, and the
                                                                    last one the count of Nones found for overall and each relationship.
    '''
    if len(eval_reports) < 1:
        raise ValueError('No EvalReports to calculate mean and standard deviation for')
    if len({eval_report.eval_name for eval_report in eval_reports}) > 1:
        raise ValueError('Input evaluations did not use the same evaluation techniques')
    rela_name_sets = {frozenset(eval_report.relationships.keys()) for eval_report in eval_reports}
    if len(rela_name_sets) > 1:
        print('Calc Mean and Stdev: Input evaluations are for different relationships. Got: ' + str(rela_name_sets))

    # creating set with all relationship names from the input eval reports
    relationship_names: set[str] = set()
    for eval_report in eval_reports:
        relationship_names = relationship_names.union(eval_report.relationships.keys())

    # creating lists for overall values and relationships values
    overall_list = []
    relationship_dict: dict[str, list[float]] = {rel:[] for rel in relationship_names}
    overall_none_count = 0
    relationship_none_count: dict[str, int] = {rel:0 for rel in relationship_names}
    for eval_report in eval_reports:
        if eval_report.overall is not None:
            overall_list.append(eval_report.overall)
        else:
            overall_none_count += 1
        for rel, value in eval_report.relationships.items():
            if value is not None:
                relationship_dict[rel].append(value)
            else:
                relationship_none_count[rel] += 1


    # we take the actual value as the mean value and a standard deviation of 0 if it is the only one input value
    # if there is no value which differs from None we will use None as the mean and standard deviation value

    # overall value
    if len(overall_list) > 1:
        overall_mean = mean(overall_list)
        overall_stdev = stdev(overall_list,overall_mean)
        overall_median = median(overall_list)
    elif len(overall_list) == 1:
        overall_mean = overall_list[0]
        overall_stdev = 0
        overall_median = overall_list[0]
    else:
        overall_mean = None
        overall_stdev = None
        overall_median = None

    # single relationship values
    relationship_mean: dict[str, float | None] = {}
    relationship_stdev: dict[str, float | None] = {}
    relationship_median: dict[str, float | None] = {}
    for rel, value_list in relationship_dict.items():
        if len(value_list) > 1:
            relationship_mean[rel] = mean(value_list)
            relationship_stdev[rel] = stdev(value_list, relationship_mean[rel])
            relationship_median[rel] = median(value_list)
        elif len(value_list) == 1:
            relationship_mean[rel] = value_list[0]
            relationship_stdev[rel] = 0
            relationship_median[rel] = value_list[0]
        else:
            relationship_mean[rel] = None
            relationship_stdev[rel] = None
            relationship_median[rel] = None

    mean_values = EvalReport(eval_name=eval_reports[0].eval_name, overall=overall_mean, relationships=relationship_mean)
    stdev_values = EvalReport(eval_name=eval_reports[0].eval_name, overall=overall_stdev, relationships=relationship_stdev)
    median_values = EvalReport(eval_name=eval_reports[0].eval_name, overall=overall_median, relationships=relationship_median)
    count_none = EvalReport(eval_name=eval_reports[0].eval_name, overall=overall_none_count, relationships=relationship_none_count)

    return (mean_values, stdev_values, median_values, count_none)


def mean_and_stdev(
        eval_reports: list[EvalReport],
        source_name1: str,
        prompt_type1: str,
        source_name2: str,
        prompt_type2: str,
        save_dir: Path,
        save_file_name: str
) -> None:
    '''Calculates the mean, median and standard deviation over the values in the provided EvalReports.
    Saves the results as an EvalSerialization in the provided directory under the provided file-name.

    Args:
        eval_reports (list[EvalReport]):    a list of EvalReports containing evaluation results for the same
                                            evaluation technique. These evaluation results will be used to calculate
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
    mean, deviation, median, count_none = calc_statistics(eval_reports)
    source1 = ModelSource(source_name=source_name1, prompt_type=prompt_type1)
    source2 = ModelSource(source_name=source_name2, prompt_type=prompt_type2)
    seria = EvalSerialization(model_source1=source1,
                              model_source2=source2,
                              std_dev=deviation,
                              mean=mean,
                              median=median,
                              pop=len(eval_reports),
                              count_None=count_none)
    # removing any file-ending and replacing it with .json
    save_file_name = save_file_name.rsplit('.', maxsplit=1)[0] + '.json'
    saving_path = save_dir / save_file_name
    seria.save(str(saving_path))


def cross_compare(elicitation_results: dict[str, list[TripleListSerialization[AbstractTriple]]], comp_technique: ModelComparison) -> dict[str, list[EvalReport]]:
    '''Compares the TripleLists of each entry of the given dict to each TripleList of each other entry of the given dict crosswise.
    I.e. for each possible combination of input-keys the resulting dict will possess a key which points to a list with the EvalReports
    between all possible combinations of TripleLists from the input-keys. Example:
        Input: {'key1': [triples1, triples2], 'key2': [triples3, triples4], 'key3': [triples5, triples6]}
        Result: {'key1_key2': [eval(triples1, triples3), eval(triples1, triples4), eval(triples2, triples3), eval(triples2, triples4)],
                 'key1_key2': [eval(triples1, triples5), eval(triples1, triples6), eval(triples2, triples5), eval(triples2, triples6)],
                 'key2_key3': [eval(triples3, triples5), eval(triples3, triples6), eval(triples4, triples5), eval(triples4, triples6)]}

    Args:
        elicitation_results (dict[str, Sequence[TripleListSerialization[AbstractTriple]]]): dictionary. Keys should be some specifier of the
                                                                                            triple lists' source. Values have to be lists of
                                                                                            Triple Lists.

    Returns:
        (dict[str, list[EvalReport]]):  dictionary which keys are the combination of each two keys in the input dict and which values
                                        are lists with the comparison results between each two TripleLists of the compared keys.
    '''
    if len(elicitation_results.keys()) < 1:
        raise ValueError('No elicitation results to perform cross compare. Need at least one key in input dictionary.')
    for key, value_list in elicitation_results.items():
        if len(value_list) == 0:
            raise ValueError('Cannot perform cross compare. List with elicitation results for key ' + str(key) + ' does not have entries.')

    comp_dict: dict[str, list[EvalReport]] = dict()
    for name1, triple_serial_list1 in elicitation_results.items():
        for name2, triple_serial_list2 in elicitation_results.items():
            if (name2 + '_' + name1 in comp_dict.keys()):
                # comparisons made with ModelComparison are symmetrical, i.e. comparing the same entries again in
                # different order does not make sense. Therefore, skipping to next iteration if entries have been compared already
                continue
            elif name1 == name2:
                # compare run results from same source against each other
                # do not compare the same run result with itself
                self_compare_list = []
                for i, elic_result in enumerate(triple_serial_list1):
                    for j in range(i+1, len(triple_serial_list2)):
                        self_compare_list.append(comp_technique.compare_models(elic_result.model_triples, triple_serial_list2[j].model_triples))
                comp_dict[name1+ '_' +name2] = self_compare_list
            else:
                # compare every run result from the first entry with every run result from the second entry
                # results in a dictionary with lists of EvalReports
                comp_dict[name1+ '_' +name2] = [comp_technique.compare_models(triples1.model_triples, triples2.model_triples) for triples1 in triple_serial_list1 for triples2 in triple_serial_list2]
    return comp_dict
