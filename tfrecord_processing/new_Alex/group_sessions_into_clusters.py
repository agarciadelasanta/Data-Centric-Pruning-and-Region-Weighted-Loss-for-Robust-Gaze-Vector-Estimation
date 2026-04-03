import os
import json
from tfrecord_manipulation import process

def list_folders(directory):
    try:
        # List all items in the given directory
        items = os.listdir(directory)
        # Filter out only folders
        folders = [item for item in items if os.path.isdir(os.path.join(directory, item))]
        return folders
    except Exception as e:
        print(f"An error occurred: {e}")
        return []

def count_files_in_subfolders(directory):
    """
    Counts the number of files in each subfolder within the given directory.
    """
    folder_file_counts = {}
    try:
        directory = os.path.abspath(directory)
        for item in os.listdir(directory):
            item_path = os.path.join(directory, item)
            if os.path.isdir(item_path):
                num_files = sum(1 for f in os.listdir(item_path) if os.path.isfile(os.path.join(item_path, f)))
                folder_file_counts[item] = num_files/3
        return folder_file_counts
    except Exception as e:
        print(f"An error occurred: {e}")
        return {}

def assign_subfolders_to_groups(folder_file_counts, num_groups=5):
    """
    Assigns subfolders to groups such that each group has a similar total number of files.
    """
    sorted_folders = sorted(folder_file_counts.items(), key=lambda x: x[1], reverse=True)
    groups = {i: [] for i in range(1, num_groups + 1)}
    group_totals = {i: 0 for i in range(1, num_groups + 1)}

    for folder, file_count in sorted_folders:
        smallest_group = min(group_totals, key=group_totals.get)
        groups[smallest_group].append(folder)
        group_totals[smallest_group] += file_count

    return groups, group_totals

def list_json_files(directory):
    """
    Lists all JSON files in the given directory.
    """
    try:
        directory = os.path.abspath(directory)
        json_files = [f for f in os.listdir(directory) if f.endswith('.json') and os.path.isfile(os.path.join(directory, f))]
        return json_files
    except Exception as e:
        print(f"An error occurred: {e}")
        return []

def save_group_info_to_json(output_file, groups, group_totals):
    """
    Saves the group information into a JSON file.
    """
    group_info = []
    for group_id, subfolders in groups.items():
        group_info.append({
            "group_id": group_id,
            "total_files": group_totals[group_id],
            "subfolders": subfolders
        })

    try:
        with open(output_file, "w", encoding="utf-8") as file:
            json.dump(group_info, file, indent=4)
        print(f"Group information saved to {output_file}")
    except Exception as e:
        print(f"An error occurred while saving group info: {e}")

# Specify the directory path
# FIXME arreglar
directory_path = R"D:\agarcia\irisbond\User_personalization\patches"
tf_folder_path = R"D:\agarcia\irisbond\User_personalization\tfrecord"
num_groups = 6

# Get the list of folders
user_list = list_folders(directory_path)

print("Folders:")
for user in user_list:
    user_folder = os.path.join(directory_path, user)
    print(f"Processing User: {user}")

    # Step 1: Count files in each subfolder
    file_counts = count_files_in_subfolders(user_folder)

    # Step 2: Assign subfolders to groups
    groups, totals = assign_subfolders_to_groups(file_counts, num_groups)

    # Save groups to a JSON file
    output_file = os.path.join(user_folder, "..//" + user + ".json")
    save_group_info_to_json(output_file, groups, totals)

    # Step 3: Process JSON files in each subfolder
    for group, subfolders in groups.items():
        for subfolder in subfolders:
            session_folder = os.path.join(user_folder, subfolder)
            json_files = list_json_files(session_folder)

            for json_file in json_files:
                json_file_path = os.path.join(session_folder, json_file)

                try:
                    with open(json_file_path, 'r', encoding='utf-8') as file:
                        data = json.load(file)

                    # Add the new key-value pair
                    data["cluster_id"] = group

                    # Write the updated JSON back to the file
                    with open(json_file_path, 'w', encoding='utf-8') as file:
                        json.dump(data, file, indent=4)

                except Exception as e:
                    print(f"An error occurred with file {json_file_path}: {e}")
    
    full_tf_path = os.path.join(tf_folder_path, tf_folder_path + "//" + user + ".tfrecord")
    for group, subfolders in groups.items():
        n_of_samples = process(user_folder, full_tf_path, group, subfolders, rename_file=True, shuffle=True)
