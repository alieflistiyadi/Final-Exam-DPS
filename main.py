# Suppress unnecessary future warnings for cleaner output
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

# Import necessary libraries
import pandas as pd                    # For data manipulation
import numpy as np                     # For splitting arrays
import threading                       # For multithreaded execution
import multiprocessing                 # For multiprocessed execution
import time                            # For benchmarking execution time

# ======================== GLOBAL HELPER FUNCTIONS ========================

# Function to sort a chunk of data by 'trip_duration'
def sort_chunk(chunk):
    return chunk.sort_values(by='trip_duration')

# Function to filter a chunk of data with trip_duration > 1000
def filter_chunk(chunk):
    return chunk[chunk['trip_duration'] > 1000]

# Helper function to format time duration in seconds to 6 decimal places
def format_seconds(s):
    return f"{s:.6f}"

# ======================== SEQUENTIAL IMPLEMENTATION ========================

# Sequential sort using pandas
def sequential_sort(data):
    return data.sort_values(by='trip_duration')

# Sequential filter using pandas
def sequential_filter(data):
    return data[data['trip_duration'] > 1000]

# ======================== THREADING IMPLEMENTATION ========================

# Sorting using 8 threads
def threaded_sort(data):
    chunks = np.array_split(data, 8)              # Split the data into 8 chunks
    output = [None] * 8                            # Placeholder for output
    threads = []

    # Thread function to sort a chunk
    def sort_chunk_thread(chunk, output, i):
        output[i] = chunk.sort_values(by='trip_duration')

    # Create and start 8 threads
    for i in range(8):
        t = threading.Thread(target=sort_chunk_thread, args=(chunks[i], output, i))
        threads.append(t)
        t.start()

    # Wait for all threads to finish
    for t in threads:
        t.join()

    return pd.concat(output)                       # Merge all sorted chunks

# Filtering using 8 threads
def threaded_filter(data):
    chunks = np.array_split(data, 8)
    output = [None] * 8
    threads = []

    # Thread function to filter a chunk
    def filter_chunk_thread(chunk, output, i):
        output[i] = chunk[chunk['trip_duration'] > 1000]

    # Create and start threads
    for i in range(8):
        t = threading.Thread(target=filter_chunk_thread, args=(chunks[i], output, i))
        threads.append(t)
        t.start()

    # Wait for all threads
    for t in threads:
        t.join()

    return pd.concat(output)

# ======================== MULTIPROCESSING IMPLEMENTATION ========================

# Sorting using 4 separate processes
def mp_sort(data):
    chunks = np.array_split(data, 4)              # Split into 4 chunks
    with multiprocessing.Pool(4) as pool:         # Create a pool of 4 processes
        result = pool.map(sort_chunk, chunks)     # Apply sorting on each chunk
    return pd.concat(result)

# Filtering using 4 processes
def mp_filter(data):
    chunks = np.array_split(data, 4)
    with multiprocessing.Pool(4) as pool:
        result = pool.map(filter_chunk, chunks)
    return pd.concat(result)

# ======================== BENCHMARK FUNCTION ========================

# Benchmark all sorting and filtering methods
def benchmark_all(data):
    results = {}

    # Sequential Sorting
    start = time.time()
    sequential_sort(data)
    results['seq_sort'] = time.time() - start

    # Sequential Filtering
    start = time.time()
    sequential_filter(data)
    results['seq_filter'] = time.time() - start

    # Threaded Sorting
    start = time.time()
    threaded_sort(data)
    results['thread_sort'] = time.time() - start

    # Threaded Filtering
    start = time.time()
    threaded_filter(data)
    results['thread_filter'] = time.time() - start

    # Multiprocessing Sorting
    start = time.time()
    mp_sort(data)
    results['mp_sort'] = time.time() - start

    # Multiprocessing Filtering
    start = time.time()
    mp_filter(data)
    results['mp_filter'] = time.time() - start

    return results

# ======================== MAIN EXECUTION ========================

if __name__ == '__main__':
    multiprocessing.freeze_support()  # Required on Windows for multiprocessing

    # Load only the trip_duration column from the dataset
    df = pd.read_csv('train.csv', usecols=['trip_duration'])

    # Create data subsets: 25%, 50%, 75%, and 100%
    data_sizes = {
        "25%": df.iloc[:len(df)//4].copy(),
        "50%": df.iloc[:len(df)//2].copy(),
        "75%": df.iloc[:(len(df)*3)//4].copy(),
        "100%": df.copy()
    }

    # Preview dataset sizes
    print("============== Dataset Preview ==============")
    for label, d in data_sizes.items():
        print(f"\n============== PROCESSING {label} OF DATA ==============")
        print(f"Current dataset size: {len(d):,} records")

    all_results = {}  # Store all results here
    print("\n=================== SEPARATED PERFORMANCE COMPARISON TABLE ===================")

    # === Sorting Performance Section ===
    print("\n=== SORTING PERFORMANCE (seconds) ===")
    print(f"{'':<12} {'Sequential':<12} {'Thread':<12} {'Multiprocessing'}")
    for label, data in data_sizes.items():
        res = benchmark_all(data)
        all_results[label] = res
        print(f"{label:<12} {res['seq_sort']:<12.6f} {res['thread_sort']:<12.6f} {res['mp_sort']:.6f}")

    # Formatted Sorting Table (nicer format)
    print("\nFormatted Sorting Table:")
    print("------------------------------------------------------------")
    print(f"{'Data Size':<10} {'Sequential':<12} {'Thread':<12} {'Multiprocessing'}")
    for label in data_sizes.keys():
        res = all_results[label]
        print(f"{label:<10} {format_seconds(res['seq_sort']):<12} {format_seconds(res['thread_sort']):<12} {format_seconds(res['mp_sort'])}")

    # === Filtering Performance Section ===
    print("\n=== FILTERING PERFORMANCE (seconds) ===")
    print(f"{'':<12} {'Sequential':<12} {'Thread':<12} {'Multiprocessing'}")
    for label in data_sizes.keys():
        res = all_results[label]
        print(f"{label:<12} {res['seq_filter']:<12.6f} {res['thread_filter']:<12.6f} {res['mp_filter']:.6f}")

    # Formatted Filtering Table
    print("\nFormatted Filtering Table:")
    print("------------------------------------------------------------")
    print(f"{'Data Size':<10} {'Sequential':<12} {'Thread':<12} {'Multiprocessing'}")
    for label in data_sizes.keys():
        res = all_results[label]
        print(f"{label:<10} {format_seconds(res['seq_filter']):<12} {format_seconds(res['thread_filter']):<12} {format_seconds(res['mp_filter'])}")

    # === Combined Table for Report ===
    print("\n=== COMBINED TABLE FOR EXAM REPORT ===")
    print(f"{'Data Size %':<12} {'Sequential (s)':<25} {'Threaded (s)':<25} {'Multiprocessing (s)'}")
    print(f"{'':<12} {'Sort':<12} {'Filter':<12} {'Sort':<12} {'Filter':<12} {'Sort':<12} {'Filter'}")
    for label in data_sizes.keys():
        res = all_results[label]
        print(f"{label:<12} "
              f"{format_seconds(res['seq_sort']):<12} {format_seconds(res['seq_filter']):<12} "
              f"{format_seconds(res['thread_sort']):<12} {format_seconds(res['thread_filter']):<12} "
              f"{format_seconds(res['mp_sort']):<12} {format_seconds(res['mp_filter'])}")
