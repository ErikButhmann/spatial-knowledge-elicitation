from pathlib import Path
import pandas as pd
import geopandas as geopd

# import main functions
from src.main import elicitate_spatial_relationship_knowledge, evaluate_binary_classification, evaluate_graph_comparison_promptvprompt, evaluate_graph_comparison_LLMvLLM, evaluate_consistency

# import Prompt Types
from src.prompts.bool_prompt import BoolPrompt
from src.prompts.cloze_prompt import ClozePrompt
from src.prompts.triple_creation_prompt import TripleCreationPrompt

# import evaluation measures
from src.evaluation.binary_classification import Accuracy, FalseNegativeRate, FalsePositiveRate, Precision, Recall, TrueNegativeRate, F1
from src.evaluation.constraint_consistency import ConditionalViolation
from src.evaluation.graph_similarity import DeltaCon, Euclidean, Jaccard

# path organization
PROJECT_ROOT = Path().resolve()
DATA_DIR = PROJECT_ROOT / 'data'

#####################################################################################
# to use this script you must make sure that the OUTPUT FOLDERS specified in the elicitation and evaluation function at the end of this script EXIST. If they do not exist the script will fail. You can specify your own folders if you wish.
# in addition you must make sure that the DATA that is linked in the Readme.md in the data directory IS AVAILABLE in the data directory
# this script creates the ground truth and elicits models of geospatial knowledge from the LLMs for the east_smal, the east, and the south case studies
# first the ground truth data is prepared using GeoPandas
# after this the functions from the main module are used to elicit and to evaluate models of geospatial knowledge
#####################################################################################

### Preparing ground truth data ####

### federal states
# loading federal states
federal_states = geopd.read_file(DATA_DIR / 'DE_VG25.gpkg', layer='vg25_lan')
# select needed columns, filter for rows which represent actual federal states and not special areas
# GEN = GeografischerName; SDV_ARS = code of administrative center; ARS = code of region
federal_states = federal_states.loc[(federal_states['GF'] == 9) & (federal_states['BSG'] == 1), ['GEN', 'SDV_ARS', 'ARS', 'geometry']]


### cities
# loading municipalities
municipalities = geopd.read_file(DATA_DIR / 'DE_VG25.gpkg', layer='vg25_gem')

## capitals
# filter municipalities for capitals using code of its administrative center
capitals = municipalities.loc[municipalities['ARS'].isin(federal_states.loc[:,'SDV_ARS']), ['GEN', 'ARS', 'geometry']]
# filter out city states (same names as federal states)
capitals = capitals.loc[~capitals['GEN'].isin(federal_states.loc[:,'GEN']), :]

## big cities
# loading population count from federal statistic
pop_count = pd.read_excel(DATA_DIR / 'pop_31122023_Auszug_GV.xlsx', sheet_name='Onlineprodukt_Gemeinden31122023', usecols='A:H, J', skiprows=6, skipfooter=12, header = None,
                          names=['Satzart', 'Textkennzeichen', 'Land', 'RB', 'Kreis', 'VB', 'Gem', 'Gemeindename', 'pop_total'],
                          dtype={'Satzart':str, 'Textkennzeichen':str, 'Land':str, 'RB':str, 'Kreis':str, 'VB':str, 'Gem':str, 'Gemeindename':str, 'pop_total':'Int64'})
# adding municipality code column to population count data
pop_count['ARS'] = pop_count['Land'] + pop_count['RB'] + pop_count['Kreis'] + pop_count['VB'] + pop_count['Gem']
# filter out capital municipalities and city states
big_cities = municipalities.loc[(~municipalities['GEN'].isin(capitals.loc[:,'GEN'])) & (~municipalities['GEN'].isin(federal_states.loc[:,'GEN'])), ['GEN', 'ARS', 'geometry']]
# joining population count to cities
big_cities = pd.merge(big_cities, pop_count, how="left", on="ARS").loc[:, ['GEN', 'ARS', 'geometry', 'pop_total']] # type: ignore
# sorting cities by population
big_cities.sort_values(by='pop_total', ascending=False, inplace=True)
big_cities_top10 = big_cities.iloc[:10, :]


### Germany
# loading Germany 
germ = geopd.read_file(DATA_DIR / 'DE_VG25.gpkg', layer='vg25_sta')
# select needed columns, filter for rows which represent actual land borders and not special areas
# GEN = GeografischerName; ARS = code of region
germ = germ.loc[germ['OBJID'] == 'DEBKGVGB00000CF0', ['GEN', 'ARS', 'geometry']]


### all administrative entities
all_entities = pd.concat([germ, federal_states.drop('SDV_ARS', axis='columns'), big_cities_top10.drop('pop_total', axis='columns'), capitals], ignore_index=True)


### translations
# dictionary with translations German -> English
GERMAN_TO_ENGLISH = {
    'Deutschland': 'Germany',
    'Schleswig-Holstein': 'Schleswig-Holstein',
    'Hamburg': 'Hamburg',
    'Niedersachsen': 'Lower Saxony',
    'Bremen': 'Bremen',
    'Nordrhein-Westfalen': 'North Rhine-Westphalia',
    'Hessen': 'Hesse',
    'Rheinland-Pfalz': 'Rhineland-Palatinate',
    'Baden-Württemberg': 'Baden-Württemberg',
    'Bayern': 'Bavaria',
    'Saarland': 'Saarland',
    'Berlin': 'Berlin',
    'Brandenburg': 'Brandenburg',
    'Mecklenburg-Vorpommern': 'Mecklenburg-Western Pomerania',
    'Sachsen': 'Saxony',
    'Sachsen-Anhalt': 'Saxony-Anhalt',
    'Thüringen': 'Thuringia',
    'Köln': 'Cologne',
    'Frankfurt am Main': 'Frankfurt',
    'Leipzig': 'Leipzig',
    'Dortmund': 'Dortmund',
    'Essen': 'Essen',
    'Nürnberg': 'Nuremberg',
    'Duisburg': 'Duisburg',
    'Bochum': 'Bochum',
    'Wuppertal': 'Wuppertal',
    'Bielefeld': 'Bielefeld',
    'Kiel': 'Kiel',
    'Hannover': 'Hanover',
    'Düsseldorf': 'Düsseldorf',
    'Wiesbaden': 'Wiesbaden',
    'Mainz': 'Mainz',
    'Stuttgart': 'Stuttgart',
    'München': 'Munich',
    'Saarbrücken': 'Saarbrücken',
    'Potsdam': 'Potsdam',
    'Schwerin': 'Schwerin',
    'Dresden': 'Dresden',
    'Magdeburg': 'Magdeburg',
    'Erfurt': 'Erfurt'
}
# apply translations to dataframe
# adds a new column which English names
all_entities['GEN_EN'] = all_entities['GEN'].apply(lambda german_name: GERMAN_TO_ENGLISH.get(german_name, german_name))



### case-study entity selection
# these variables store the actual selection of entities for the respective case studies
# east
entities_selection_east = all_entities[all_entities['GEN_EN'].isin(['Germany', 'Berlin', 'Brandenburg', 'Mecklenburg-Western Pomerania', 'Saxony', 'Saxony-Anhalt', 'Thuringia', 'Leipzig', 'Potsdam', 'Schwerin', 'Dresden', 'Magdeburg', 'Erfurt']) ]

# east-small
entities_selection_east_small = all_entities[all_entities['GEN_EN'].isin(['Germany', 'Saxony', 'Thuringia', 'Leipzig', 'Dresden', 'Erfurt']) ]

# south
entities_selection_south = all_entities[all_entities['GEN_EN'].isin(['Germany', 'Bavaria', 'Baden-Württemberg', 'Nuremberg', 'Stuttgart', 'Munich']) ]


#####################################################################################
#### elicitation and evaluation ####

# eliciting knowledge from LLMs
elicitate_spatial_relationship_knowledge(entities=entities_selection_south, #type: ignore
                                         name_col='GEN_EN',
                                         relationships=[geopd.GeoSeries.disjoint, geopd.GeoSeries.within, geopd.GeoSeries.contains, geopd.GeoSeries.touches],
                                         prompts=[BoolPrompt, ClozePrompt, TripleCreationPrompt],
                                         llms= ['qwen3-235b-a22b', 'deepseek-r1', 'gemma-3-27b-it', 'claude-sonnet-4', 'gemini-2.5-flash', 'gpt-5-mini'],
                                         runs=5,
                                         save_folder=str(DATA_DIR / 'results' / 'south'))

elicitate_spatial_relationship_knowledge(entities=entities_selection_east_small, #type: ignore
                                         name_col='GEN_EN',
                                         relationships=[geopd.GeoSeries.disjoint, geopd.GeoSeries.within, geopd.GeoSeries.contains, geopd.GeoSeries.touches],
                                         prompts=[BoolPrompt, ClozePrompt, TripleCreationPrompt],
                                         llms= ['qwen3-235b-a22b', 'deepseek-r1', 'gemma-3-27b-it', 'claude-sonnet-4', 'gemini-2.5-flash', 'gpt-5-mini'],
                                         runs=5,
                                         save_folder=str(DATA_DIR / 'results' / 'east_small'))

# qwen3-235b-a22b produces timeout errors because it takes too long to answer cloze-prompts (and presumably BoolPrompts)
# Therefore, I remove qwen3-235b-a22b here from the list of LLMs
elicitate_spatial_relationship_knowledge(entities=entities_selection_east, #type: ignore
                                         name_col='GEN_EN',
                                         relationships=[geopd.GeoSeries.disjoint, geopd.GeoSeries.within, geopd.GeoSeries.contains, geopd.GeoSeries.touches],
                                         prompts=[BoolPrompt, ClozePrompt, TripleCreationPrompt],
                                         llms= ['deepseek-r1', 'gemma-3-27b-it', 'claude-sonnet-4', 'gemini-2.5-flash', 'gpt-5-mini'],
                                         runs=5,
                                         save_folder=str(DATA_DIR / 'results' / 'east'))


# evaluation with binary classification metrics
evaluate_binary_classification(result_folder=str(DATA_DIR / 'results' / 'south'),
                                            eval_techniques=[Accuracy, Precision, Recall, TrueNegativeRate, FalsePositiveRate, FalseNegativeRate, F1])

evaluate_binary_classification(result_folder=str(DATA_DIR / 'results' / 'east_small'),
                                            eval_techniques=[Accuracy, Precision, Recall, TrueNegativeRate, FalsePositiveRate, FalseNegativeRate, F1])

evaluate_binary_classification(result_folder=str(DATA_DIR / 'results' / 'east'),
                                            eval_techniques=[Accuracy, Precision, Recall, TrueNegativeRate, FalsePositiveRate, FalseNegativeRate, F1])


# evaluation with graph comparison prompt vs. prompt
# the following three functions produce results that were not part of the original thesis but were implemented anyways
evaluate_graph_comparison_promptvprompt(result_folder=str(DATA_DIR / 'results' / 'south'),
                                            eval_techniques=[DeltaCon, Euclidean, Jaccard])

evaluate_graph_comparison_promptvprompt(result_folder=str(DATA_DIR / 'results' / 'east_small'),
                                            eval_techniques=[DeltaCon, Euclidean, Jaccard])

evaluate_graph_comparison_promptvprompt(result_folder=str(DATA_DIR / 'results' / 'east'),
                                            eval_techniques=[DeltaCon, Euclidean, Jaccard])


# evaluation with graph comparison LLM vs. LLM
evaluate_graph_comparison_LLMvLLM(result_folder=str(DATA_DIR / 'results' / 'south'),
                                            eval_techniques=[DeltaCon, Euclidean, Jaccard])

evaluate_graph_comparison_LLMvLLM(result_folder=str(DATA_DIR / 'results' / 'east_small'),
                                            eval_techniques=[DeltaCon, Euclidean, Jaccard])

evaluate_graph_comparison_LLMvLLM(result_folder=str(DATA_DIR / 'results' / 'east'),
                                            eval_techniques=[DeltaCon, Euclidean, Jaccard])


# evaluation with consistency
evaluate_consistency(result_folder=str(DATA_DIR / 'results' / 'south'),
                                                    eval_techniques=[ConditionalViolation])

evaluate_consistency(result_folder=str(DATA_DIR / 'results' / 'east_small'),
                                                    eval_techniques=[ConditionalViolation])

evaluate_consistency(result_folder=str(DATA_DIR / 'results' / 'east'),
                                                    eval_techniques=[ConditionalViolation])
