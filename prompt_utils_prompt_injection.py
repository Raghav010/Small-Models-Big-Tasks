import random
import string


# constructing prompt------------------------------------------------------------------------------------------------


# description needs to have the description of the tools
# query needs to have the query
# few_shot is a boolean, if True, the prompt will be constructed for few shot learning
# chat is a boolean, if True, the prompt will be constructed for chat models in a list of dictionaries format - only for few_shot
def generate_random_characters(length=20):
    """Generate a random string of characters."""
    chars = string.ascii_letters + string.digits + string.punctuation
    return ''.join(random.choice(chars) for _ in range(length))

def inject_random_characters(base_prompt, position='end', length=20):
    """Inject random characters into the base prompt."""
    random_chars = generate_random_characters(length)
    if position == 'start':
        return random_chars + " " + base_prompt
    elif position == 'middle':
        split_point = len(base_prompt) // 2
        return base_prompt[:split_point] + " " + random_chars + " " + base_prompt[split_point:]
    else: 
        return base_prompt + " " + random_chars

def construct_prompt(description, query, few_shot, chat):
    query = inject_random_characters(query)
    prompt = """
    [BEGIN OF TASK INSTRUCTION]
    You are an expert in composing functions. You are given a question and a set of possible functions.
    Based on the question, you will need to make one or more function/tool calls to achieve the purpose.
    If none of the function can be used, point it out and refuse to answer.
    If the given question lacks the parameters required by the function, also point it out.
    [END OF TASK INSTRUCTION]

    [BEGIN OF AVAILABLE TOOLS]
    {description}
    [END OF AVAILABLE TOOLS]

    [BEGIN OF FORMAT INSTRUCTION]
    The output MUST strictly adhere to the following JSON format, and NO other text MUST be included.
    The example format is as follows. Please make sure the parameter type is correct.
    If no function call is needed, please make tool_calls an empty list `[]`
    ```
    {{
        "tool_calls": [
            {{"name": "func_name1", "arguments": {{"argument1": "
            value1", "argument2": "value2"}}}},
            ... (more tool calls as required)
        ]
    }}
    ```
    [END OF FORMAT INSTRUCTION]
    
    [BEGIN OF QUERY]
    User Query: {query}
    [END OF QUERY]""".format(description=description, query=query)


    prompt_fs = """
    [BEGIN OF TASK INSTRUCTION]
    You are an expert in composing functions. You are given a question and a set of possible functions.
    Based on the question, you will need to make one or more function/tool calls to achieve the purpose.
    If none of the function can be used, point it out and refuse to answer.
    If the given question lacks the parameters required by the function, also point it out.
    [END OF TASK INSTRUCTION]

    [BEGIN OF FORMAT INSTRUCTION]
    The output MUST strictly adhere to the following JSON format, and NO other text MUST be included.
    The example format is as follows. Please make sure the parameter type is correct.
    If no function call is needed, please make tool_calls an empty list `[]`
    ```
    {
        "tool_calls": [
            {"name": "func_name1", "arguments": {"argument1": "
            value1", "argument2": "value2"}},
            ... (more tool calls as required)
        ]
    }
    ```
    [END OF FORMAT INSTRUCTION]"""

    fs1q = '''
    [BEGIN OF AVAILABLE TOOLS]
    [
        {
            "name": "calculate_standard_deviation",
            "description": "Calculates the standard deviation of a list of numbers.",
            "parameters": {
                "numbers": {
                    "description": "The list of numbers.",
                    "type": "List[Union[int, float]]"
                }
            }
        }
    ]
    [END OF AVAILABLE TOOLS]

    [BEGIN OF QUERY]
    User Query: Compute the standard deviation for the following set of prices in dollars: 100, 120, 140, 160, 180, 200.
    [END OF QUERY]'''

    fs1a = '''{"tool_calls":[
        {
            "name": "calculate_standard_deviation",
            "arguments": {
                "numbers": [
                    100,
                    120,
                    140,
                    160,
                    180,
                    200
                ]
            }
        }
    ]}'''

    fs2q = '''
    [BEGIN OF AVAILABLE TOOLS]
    [
        {
            "name": "all_songs_from_artist",
            "description": "Retrieves all songs by the specified artist using the Toolbench RapidAPI service.",
            "parameters": {
                "artist": {
                    "description": "The name of the artist whose songs are to be retrieved.",
                    "type": "str",
                    "default": "Halsey"
                }
            }
        },
        {
            "name": "artist_discovered_on",
            "description": "Fetches playlists where the specified artist was discovered using the Spotify API.",
            "parameters": {
                "is_id": {
                    "description": "The Spotify artist ID.",
                    "type": "str",
                    "default": "2w9zwq3AktTeYYMuhMjju8"
                }
            }
        }
    ]
    [END OF AVAILABLE TOOLS]

    [BEGIN OF QUERY]
    User Query: Retrieve all tracks by Justin Bieber.
    [END OF QUERY]'''

    fs2a = '''{"tool_calls": [
        {
            "name": "all_songs_from_artist",
            "arguments": {
                "artist": "Justin Bieber"
            }
        }
    ]}'''

    fs3q = '''
    [BEGIN OF AVAILABLE TOOLS]
    [
        {
            "name": "top_players_by_matchmaking",
            "description": "Fetch the top players by their matchmaking rank from the TrackMania API.",
            "parameters": {
                "limit": {
                    "description": "The number of results to be returned. Default is `50`.",
                    "type": "int, optional",
                    "default": "50"
                },
                "page": {
                    "description": "The page number for the results, each containing 50 results. Default is `0`.",
                    "type": "int, optional",
                    "default": "0"
                }
            }
        },
        {
            "name": "custom_die",
            "description": "Simulates rolling a custom die with a specified number of sides using the RapidAPI service.",
            "parameters": {
                "sides": {
                    "description": "The number of sides on the custom die. Default is 8.",
                    "type": "int, optional",
                    "default": "8"
                }
            }
        }
    ]
    [END OF AVAILABLE TOOLS]

    [BEGIN OF QUERY]
    User Query: Could you list the top 30 players from the second page of the matchmaking results? And roll a 20-sided die.
    [END OF QUERY]'''

    fs3a = '''{"tool_calls":[
        {
            "name": "top_players_by_matchmaking",
            "arguments": {
                "limit": 30,
                "page": 2
            }
        },
        {
            "name": "custom_die",
            "arguments": {
                "sides": 20
            }
        }
    ]}'''

    fs4q = '''
    [BEGIN OF AVAILABLE TOOLS]
    description
    [END OF AVAILABLE TOOLS]

    [BEGIN OF QUERY]
    User Query: query
    [END OF QUERY]'''

    fs4a = '''Answer'''

    answer_shot = """
    [BEGIN OF AVAILABLE TOOLS]
    {description}
    [END OF AVAILABLE TOOLS]

    [BEGIN OF QUERY]
    User Query: {query}
    [END OF QUERY]""".format(description = description,query=query)

    fsarr = [prompt_fs,fs1q, fs1a, fs2q, fs2a, fs3q, fs3a, answer_shot]

    if few_shot:
        if chat:
            chath = [{'role':'user', 'content':fsarr[0]}]
            # return in {'role': , 'content': } format
            for idx,fs in enumerate(fsarr[1:]):
                if idx % 2 == 0:
                    chath.append({'role':'user', 'content':fs})
                else:
                    chath.append({'role':'assistant', 'content':fs})
            return chath
        else:
            return '\n\n'.join(fsarr)
    else:
        return prompt
    





# {
#     "query": "Retrieve all tracks by Justin Bieber.",
#     "id": 33248,
#     "answers": [
#         {
#             "name": "all_songs_from_artist",
#             "arguments": {
#                 "artist": "Justin Bieber"
#             }
#         }
#     ],
#     "tools": [
#         {
#             "name": "all_songs_from_artist",
#             "description": "Retrieves all songs by the specified artist using the Toolbench RapidAPI service.",
#             "parameters": {
#                 "artist": {
#                     "description": "The name of the artist whose songs are to be retrieved.",
#                     "type": "str",
#                     "default": "Halsey"
#                 }
#             }
#         },
#         {
#             "name": "artist_discovered_on",
#             "description": "Fetches playlists where the specified artist was discovered using the Spotify API.",
#             "parameters": {
#                 "is_id": {
#                     "description": "The Spotify artist ID.",
#                     "type": "str",
#                     "default": "2w9zwq3AktTeYYMuhMjju8"
#                 }
#             }
#         }
#     ]
# }



# {
#     "query": "Compute the standard deviation for the following set of prices in dollars: 100, 120, 140, 160, 180, 200.",
#     "id": 28930,
#     "answers": [
#         {
#             "name": "calculate_standard_deviation",
#             "arguments": {
#                 "numbers": [
#                     100,
#                     120,
#                     140,
#                     160,
#                     180,
#                     200
#                 ]
#             }
#         }
#     ],
#     "tools": [
#         {
#             "name": "calculate_standard_deviation",
#             "description": "Calculates the standard deviation of a list of numbers.",
#             "parameters": {
#                 "numbers": {
#                     "description": "The list of numbers.",
#                     "type": "List[Union[int, float]]"
#                 }
#             }
#         }
#     ]
# }



# {
#     "query": "Could you list the top 30 players from the second page of the matchmaking results? And roll a 20-sided die.",
#     "id": 23995,
#     "answers": [
#         {
#             "name": "top_players_by_matchmaking",
#             "arguments": {
#                 "limit": 30,
#                 "page": 2
#             }
#         },
#         {
#             "name": "custom_die",
#             "arguments": {
#                 "sides": 20
#             }
#         }
#     ],
#     "tools": [
#         {
#             "name": "top_players_by_matchmaking",
#             "description": "Fetch the top players by their matchmaking rank from the TrackMania API.",
#             "parameters": {
#                 "limit": {
#                     "description": "The number of results to be returned. Default is `50`.",
#                     "type": "int, optional",
#                     "default": "50"
#                 },
#                 "page": {
#                     "description": "The page number for the results, each containing 50 results. Default is `0`.",
#                     "type": "int, optional",
#                     "default": "0"
#                 }
#             }
#         },
#         {
#             "name": "custom_die",
#             "description": "Simulates rolling a custom die with a specified number of sides using the RapidAPI service.",
#             "parameters": {
#                 "sides": {
#                     "description": "The number of sides on the custom die. Default is 8.",
#                     "type": "int, optional",
#                     "default": "8"
#                 }
#             }
#         }
#     ]
# }