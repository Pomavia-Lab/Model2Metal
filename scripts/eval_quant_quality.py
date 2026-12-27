#!/usr/bin/env python3
"""Two-Layer Weight & Runtime Fidelity Evaluation Suite for Model2Metal (v2.0 + v2.1).

Thin CLI entrypoint and v2.0 compatibility facade delegating core engines to `scripts/quality_eval/`:
- `scripts/quality_eval/manifest.py`: Frozen `M2M-QSuite v2.1` SHA-256 verification & loaders
- `scripts/quality_eval/runner_api.py`: Concurrent OpenAI-compatible 841-prompt runner & JSONL resume
- `scripts/quality_eval/scorers/`: Deterministic LCB sandbox, BFCL AST, MATH+GPQA, and IFEval scorers
- `scripts/quality_eval/kld_engine.py`: Dual-backend (GGUF + MLX) 4-domain 16K KLD + Top-1 agreement
- `scripts/quality_eval/media_eval.py`: 10-prompt Image / 5-prompt Video SSIM + LPIPS evaluation
- `scripts/quality_eval/apply_and_audit.py`: v2.1 Recovery/CI aggregation, sanitization, atomic meta update & audit
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.quality_eval.apply_and_audit import (  # noqa: E402
    apply_results_to_repo,
    assert_clean_public_payload,
    audit_repo_quant_quality_coverage,
    build_quant_quality_block,
    compute_corpus_loop_rate,
    compute_dim_recovery,
    compute_recovery_ci95_pct,
    compute_v21_variant_entry,
    detect_ngram_loop,
    sanitize_telemetry_obj,
    sanitize_text,
    update_meta_yaml_quant_quality,
    wilson_ci95_half_width,
)
from scripts.quality_eval.kld_engine import (  # noqa: E402
    aggregate_4domain_kld,
    check_cross_format_kld_alignment,
    collect_api_top_logprobs,
    compute_kld_against_compact_ref,
    compute_kld_and_top1_against_compact_ref,
    compute_kld_and_top1_from_logits,
    compute_kld_and_top1_from_logits_files,
    compute_ppl_and_kld_from_logits,
    compute_streaming_kld_and_top1,
    compute_topk_logprobs_kld_and_top1,
    eval_api_logprobs_kld_delta,
    eval_bf16_to_fp16_numeric_delta,
    eval_cross_format_mlx_vs_gguf_logits,
    eval_gguf_4domain_kld,
    eval_mlx_4domain_kld,
    extract_compact_ref_dist,
    parse_llama_logits_file,
    parse_llama_perplexity_output,
    run_gguf_perplexity_and_kld as _run_gguf_perplexity_and_kld_impl,
    write_llama_logits_file,
)
from scripts.quality_eval.media_eval import (  # noqa: E402
    compare_media_files,
    compute_lpips,
    compute_ssim,
    evaluate_media_suite,
)

# ---------------------------------------------------------------------------
# Frozen Canonical v2.0 Corpora & Probes (Preserved 100% for Backward Compat)
# ---------------------------------------------------------------------------

FROZEN_WIKI_CORPUS = textwrap.dedent(
    """\
    = Architecture of Unified Memory Processors =

    In modern system-on-chip designs, unified memory architecture integrates high-bandwidth low-power dynamic random-access memory directly onto the processor interposer package. Unlike discrete graphics cards that transfer tensors across a peripheral component interconnect bus, a unified memory fabric enables central processing cores, graphics execution clusters, neural matrix accelerators, and media decode engines to address identical physical page frames without host-to-device copies. Coherency controllers maintain cache line states across heterogeneous compute domains while memory controllers interleave traffic across sixteen to thirty-two independent channels, achieving sustained bandwidths exceeding eight hundred gigabytes per second on ultra-wide silicon packages.

    = Quantum Harmonic Oscillator and Coherent States =

    In quantum mechanics, the harmonic oscillator describes a particle experiencing a restoring force proportional to its displacement from equilibrium. Solving the time-independent Schrodinger equation yields discrete energy eigenvalues equally spaced by Planck's reduced constant multiplied by the angular frequency, with a non-zero ground-state energy arising directly from canonical commutation relations between position and momentum operators. Ladder operators introduced by Paul Dirac raise and lower eigenstates algebraically without solving differential equations in coordinate space, forming the mathematical foundation for quantized electromagnetic radiation modes in cavity quantum electrodynamics.

    = Cellular Respiration and Oxidative Phosphorylation =

    Eukaryotic cells conserve chemical energy from nutrient oxidation primarily within the inner mitochondrial membrane through oxidative phosphorylation. Reduced nicotinamide adenine dinucleotide and flavin adenine dinucleotide donate electrons to a sequence of multiprotein respiratory complexes that pump protons from the mitochondrial matrix into the intermembrane space. The resulting electrochemical proton gradient drives adenosine triphosphate synthase, a rotary molecular motor whose catalytic beta subunits undergo sequential conformational transitions to phosphorylate adenosine diphosphate at high thermodynamic efficiency.

    = Orbital Mechanics and Hohmann Transfer Trajectories =

    A Hohmann transfer orbit is an elliptical spacecraft trajectory used to transfer between two coplanar circular orbits of different radii around a central gravitating body using two impulsive engine burns. First derived by Walter Hohmann in 1925, the maneuver applies a prograde velocity increment at periapsis to enter the transfer ellipse and a second prograde increment at apoapsis to circularize at the target altitude. Although bi-elliptic transfers can require slightly less propellant for extreme orbital radius ratios exceeding 11.94, the Hohmann transfer minimizes delta-v for most planetary and geostationary mission profiles.
    """
).strip()

FROZEN_CODE_CORPUS = textwrap.dedent(
    """\
    from __future__ import annotations
    from dataclasses import dataclass
    from typing import Generic, Iterable, Optional, TypeVar

    T = TypeVar("T")


    class FenwickTree:
        \"\"\"1-indexed binary indexed tree supporting O(log N) prefix sums and point updates.\"\"\"

        def __init__(self, values: Iterable[float]) -> None:
            arr = [float(v) for v in values]
            self._n = len(arr)
            self._bit = [0.0] * (self._n + 1)
            for idx, val in enumerate(arr, start=1):
                self._bit[idx] += val
                parent = idx + (idx & -idx)
                if parent <= self._n:
                    self._bit[parent] += self._bit[idx]

        def add(self, index: int, delta: float) -> None:
            if not (0 <= index < self._n):
                raise IndexError(f"index {index} out of bounds for size {self._n}")
            pos = index + 1
            while pos <= self._n:
                self._bit[pos] += delta
                pos += pos & -pos

        def prefix_sum(self, count: int) -> float:
            pos = max(0, min(count, self._n))
            total = 0.0
            while pos > 0:
                total += self._bit[pos]
                pos -= pos & -pos
            return total

        def range_sum(self, left: int, right: int) -> float:
            if right <= left:
                return 0.0
            return self.prefix_sum(right) - self.prefix_sum(left)


    // Rust lock-free single-producer single-consumer ring buffer index arithmetic
    pub struct SpscRing<T, const N: usize> {
        slots: [Option<T>; N],
        head: usize,
        tail: usize,
    }

    impl<T, const N: usize> SpscRing<T, N> {
        pub fn capacity(&self) -> usize {
            N.saturating_sub(1)
        }

        pub fn len(&self) -> usize {
            (self.tail + N - self.head) % N
        }

        pub fn push(&mut self, item: T) -> Result<(), T> {
            let next = (self.tail + 1) % N;
            if next == self.head {
                return Err(item);
            }
            self.slots[self.tail] = Some(item);
            self.tail = next;
            Ok(())
        }

        pub fn pop(&mut self) -> Option<T> {
            if self.head == self.tail {
                return None;
            }
            let item = self.slots[self.head].take();
            self.head = (self.head + 1) % N;
            item
        }
    }
    """
).strip()

FROZEN_HUMANEVAL_PROBES: tuple[dict[str, str], ...] = (
    {
        "id": "HE_000_has_close_elements",
        "entry_point": "has_close_elements",
        "prompt": (
            "Write a Python function `has_close_elements(numbers: list[float], threshold: float) -> bool` "
            "that returns True if any two distinct elements in `numbers` are closer to each other than "
            "`threshold` (strictly `< threshold`), and False otherwise. Return ONLY valid Python code."
        ),
        "test": (
            "assert has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3) is True\n"
            "assert has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05) is False\n"
            "assert has_close_elements([1.0, 2.0, 5.9, 4.0, 5.0], 0.95) is True\n"
            "assert has_close_elements([1.0, 2.0, 3.0], 0.5) is False\n"
        ),
    },
    {
        "id": "HE_001_separate_paren_groups",
        "entry_point": "separate_paren_groups",
        "prompt": (
            "Write a Python function `separate_paren_groups(paren_string: str) -> list[str]` that ignores spaces "
            "and splits `paren_string` into separate top-level balanced parenthesis groups. "
            "Example: `'( ) (( )) (( )( ))'` -> `['()', '(())', '(()())']`. Return ONLY valid Python code."
        ),
        "test": (
            "assert separate_paren_groups('(()()) ((())) () ((())()())') == ['(()())', '((()))', '()', '((())()())']\n"
            "assert separate_paren_groups('() (()) ((())) (((())))') == ['()', '(())', '((()))', '(((())))']\n"
        ),
    },
    {
        "id": "HE_003_below_zero",
        "entry_point": "below_zero",
        "prompt": (
            "Write a Python function `below_zero(operations: list[int]) -> bool` starting from balance 0 "
            "that applies each deposit/withdrawal in `operations` and returns True as soon as the balance "
            "falls strictly below 0, otherwise False. Return ONLY valid Python code."
        ),
        "test": (
            "assert below_zero([1, 2, 3]) is False\n"
            "assert below_zero([1, 2, -4, 5]) is True\n"
            "assert below_zero([1, -1, 2, -2, 5, -5, 4, -4]) is False\n"
        ),
    },
    {
        "id": "HE_005_intersperse",
        "entry_point": "intersperse",
        "prompt": (
            "Write a Python function `intersperse(numbers: list[int], delimeter: int) -> list[int]` "
            "that inserts `delimeter` between every two consecutive elements of `numbers`. "
            "Return ONLY valid Python code."
        ),
        "test": (
            "assert intersperse([], 7) == []\n"
            "assert intersperse([5, 6, 3, 2], 8) == [5, 8, 6, 8, 3, 8, 2]\n"
            "assert intersperse([2, 2, 2], 2) == [2, 2, 2, 2, 2]\n"
        ),
    },
    {
        "id": "HE_006_parse_nested_parens",
        "entry_point": "parse_nested_parens",
        "prompt": (
            "Write a Python function `parse_nested_parens(paren_string: str) -> list[int]` taking space-separated "
            "groups of parentheses and returning the maximum nesting depth for each non-empty group. "
            "Example: `'(()()) ((())) () ((())()())'` -> `[2, 3, 1, 3]`. Return ONLY valid Python code."
        ),
        "test": (
            "assert parse_nested_parens('(()()) ((())) () ((())()())') == [2, 3, 1, 3]\n"
            "assert parse_nested_parens('() (()) ((())) (((())))') == [1, 2, 3, 4]\n"
        ),
    },
    {
        "id": "HE_009_rolling_max",
        "entry_point": "rolling_max",
        "prompt": (
            "Write a Python function `rolling_max(numbers: list[int]) -> list[int]` that generates a list "
            "of rolling maximum elements found until the given moment in the sequence. Return ONLY valid Python code."
        ),
        "test": (
            "assert rolling_max([]) == []\n"
            "assert rolling_max([1, 2, 3, 2, 3, 4, 2]) == [1, 2, 3, 3, 3, 4, 4]\n"
            "assert rolling_max([4, 3, 2, 1]) == [4, 4, 4, 4]\n"
        ),
    },
    {
        "id": "HE_010_make_palindrome",
        "entry_point": "make_palindrome",
        "prompt": (
            "Write a Python function `make_palindrome(string: str) -> str` that finds the shortest palindrome "
            "that begins with `string` (by finding the longest palindromic suffix of `string` and appending "
            "the reverse of the preceding prefix). Return ONLY valid Python code."
        ),
        "test": (
            "assert make_palindrome('') == ''\n"
            "assert make_palindrome('cat') == 'catac'\n"
            "assert make_palindrome('cata') == 'catac'\n"
            "assert make_palindrome('xyx') == 'xyx'\n"
        ),
    },
    {
        "id": "HE_011_string_xor",
        "entry_point": "string_xor",
        "prompt": (
            "Write a Python function `string_xor(a: str, b: str) -> str` taking two equal-length binary strings "
            "consisting only of `'1'` and `'0'`, performing bitwise XOR, and returning the resulting binary string. "
            "Return ONLY valid Python code."
        ),
        "test": (
            "assert string_xor('010', '110') == '100'\n"
            "assert string_xor('1', '1') == '0'\n"
            "assert string_xor('0101', '0000') == '0101'\n"
        ),
    },
    {
        "id": "HE_013_greatest_common_divisor",
        "entry_point": "greatest_common_divisor",
        "prompt": (
            "Write a Python function `greatest_common_divisor(a: int, b: int) -> int` that returns the "
            "greatest common divisor of two positive integers `a` and `b`. Return ONLY valid Python code."
        ),
        "test": (
            "assert greatest_common_divisor(3, 7) == 1\n"
            "assert greatest_common_divisor(10, 15) == 5\n"
            "assert greatest_common_divisor(49, 14) == 7\n"
            "assert greatest_common_divisor(144, 60) == 12\n"
        ),
    },
    {
        "id": "HE_025_factorize",
        "entry_point": "factorize",
        "prompt": (
            "Write a Python function `factorize(n: int) -> list[int]` returning the prime factors of integer `n` "
            "(n >= 2) in ascending order, with each prime listed as many times as its multiplicity. "
            "Example: `factorize(70) == [2, 5, 7]`, `factorize(8) == [2, 2, 2]`. Return ONLY valid Python code."
        ),
        "test": (
            "assert factorize(8) == [2, 2, 2]\n"
            "assert factorize(25) == [5, 5]\n"
            "assert factorize(70) == [2, 5, 7]\n"
            "assert factorize(3 * 19 * 19 * 7) == [3, 7, 19, 19]\n"
        ),
    },
    {
        "id": "HE_026_remove_duplicates",
        "entry_point": "remove_duplicates",
        "prompt": (
            "Write a Python function `remove_duplicates(numbers: list[int]) -> list[int]` that removes ALL "
            "elements occurring more than once in `numbers` (keeping only elements with count == 1 in original order). "
            "Example: `[1, 2, 3, 2, 4]` -> `[1, 3, 4]`. Return ONLY valid Python code."
        ),
        "test": (
            "assert remove_duplicates([]) == []\n"
            "assert remove_duplicates([1, 2, 3, 4]) == [1, 2, 3, 4]\n"
            "assert remove_duplicates([1, 2, 3, 2, 4, 3, 5]) == [1, 4, 5]\n"
        ),
    },
    {
        "id": "HE_027_flip_case",
        "entry_point": "flip_case",
        "prompt": (
            "Write a Python function `flip_case(string: str) -> str` that flips lowercase characters to uppercase "
            "and uppercase characters to lowercase. Return ONLY valid Python code."
        ),
        "test": (
            "assert flip_case('') == ''\n"
            "assert flip_case('Hello!') == 'hELLO!'\n"
            "assert flip_case('Model2Metal') == 'mODEL2mETAL'\n"
        ),
    },
    {
        "id": "HE_021_rescale_to_unit",
        "entry_point": "rescale_to_unit",
        "prompt": (
            "Write a Python function `rescale_to_unit(numbers: list[float]) -> list[float]` (given at least two "
            "distinct numbers) applying a linear transform so the smallest becomes 0.0 and largest becomes 1.0. "
            "Return ONLY valid Python code."
        ),
        "test": (
            "res = rescale_to_unit([1.0, 2.0, 3.0, 4.0, 5.0])\n"
            "assert all(abs(a - b) < 1e-6 for a, b in zip(res, [0.0, 0.25, 0.5, 0.75, 1.0]))\n"
            "res2 = rescale_to_unit([2.0, 49.9])\n"
            "assert abs(res2[0] - 0.0) < 1e-6 and abs(res2[1] - 1.0) < 1e-6\n"
        ),
    },
    {
        "id": "HE_043_pairs_sum_to_zero",
        "entry_point": "pairs_sum_to_zero",
        "prompt": (
            "Write a Python function `pairs_sum_to_zero(l: list[int]) -> bool` returning True if there are two "
            "distinct indices `i != j` in `l` such that `l[i] + l[j] == 0`, else False. Return ONLY valid Python code."
        ),
        "test": (
            "assert pairs_sum_to_zero([1, 3, 5, 0]) is False\n"
            "assert pairs_sum_to_zero([1, 3, -2, 1]) is False\n"
            "assert pairs_sum_to_zero([2, 4, -5, 3, 5, 7]) is True\n"
            "assert pairs_sum_to_zero([0, 0]) is True\n"
        ),
    },
    {
        "id": "HE_059_largest_prime_factor",
        "entry_point": "largest_prime_factor",
        "prompt": (
            "Write a Python function `largest_prime_factor(n: int) -> int` returning the largest prime factor "
            "of integer `n > 1` (`n` is not prime). Example: `largest_prime_factor(13195) == 29`. "
            "Return ONLY valid Python code."
        ),
        "test": (
            "assert largest_prime_factor(15) == 5\n"
            "assert largest_prime_factor(27) == 3\n"
            "assert largest_prime_factor(63) == 7\n"
            "assert largest_prime_factor(13195) == 29\n"
        ),
    },
    {
        "id": "HE_069_search_freq",
        "entry_point": "search",
        "prompt": (
            "Write a Python function `search(lst: list[int]) -> int` taking a non-empty list of positive integers "
            "and returning the greatest integer `x > 0` whose frequency in `lst` is greater than or equal to `x` "
            "(or `-1` if no such integer exists). Return ONLY valid Python code."
        ),
        "test": (
            "assert search([4, 1, 2, 2, 3, 1]) == 2\n"
            "assert search([1, 2, 2, 3, 3, 3, 4, 4, 4]) == 3\n"
            "assert search([5, 5, 4, 4, 4]) == -1\n"
        ),
    },
)

FROZEN_GSM8K_PROBES: tuple[dict[str, Any], ...] = (
    {"id": "GSM_01", "q": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May? End with `#### <number>`.", "ans": 72},
    {"id": "GSM_02", "q": "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of babysitting. How much did she earn in dollars? End with `#### <number>`.", "ans": 10},
    {"id": "GSM_03", "q": "Betty is saving money for a new wallet which costs $100. Betty has only half of the money she needs. Her parents decided to give her $15 for that purpose, and her grandparents twice as much as her parents. How much more money does Betty need to buy the wallet? End with `#### <number>`.", "ans": 5},
    {"id": "GSM_04", "q": "Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and today, she read twice as many pages as yesterday. If she wants to read half of the remaining pages tomorrow, how many pages should she read tomorrow? End with `#### <number>`.", "ans": 42},
    {"id": "GSM_05", "q": "James writes a 3-page letter to 2 different friends twice a week. How many pages does he write a year (52 weeks)? End with `#### <number>`.", "ans": 624},
    {"id": "GSM_06", "q": "Mark has a garden with flowers. He planted plants of three different colors in it. Ten of them are yellow, and there are 80% more of those in purple. There are only 25% as many green flowers as there are yellow and purple flowers combined. How many flowers does Mark have in his garden? End with `#### <number>`.", "ans": 35},
    {"id": "GSM_07", "q": "Albert is wondering how much pizza he can eat in one day. He buys 2 large pizzas and 2 small pizzas. A large pizza has 16 slices and a small pizza has 8 slices. If he eats it all, how many pieces does he eat that day? End with `#### <number>`.", "ans": 48},
    {"id": "GSM_08", "q": "Ken created a care package to send to his brother, who was away at boarding school. Ken placed a box on a scale, and then he poured into the box enough jelly beans to bring the weight to 2 pounds. Then, he added enough brownies to cause the weight to triple. Next, he added another 2 pounds of jelly beans. And finally, he added enough gummy worms to double the weight once again. What was the final weight of the box of goodies, in pounds? End with `#### <number>`.", "ans": 16},
    {"id": "GSM_09", "q": "Alexis is applying for a new job and bought a new set of business clothes to wear to the interview. She went to a department store with a budget of $200 and spent $30 on a button-up shirt, $46 on suit pants, $38 on a suit coat, $11 on socks, and $18 on a belt. She also purchased a pair of shoes, but lost the receipt for them. She has $16 left from her budget. How much did Alexis pay for the shoes? End with `#### <number>`.", "ans": 41},
    {"id": "GSM_10", "q": "Tina makes $18.00 an hour. If she works more than 8 hours per shift, she is eligible for overtime, which is paid by your hourly wage + 1/2 your hourly wage. If she works 10 hours every day for 5 days, how much money does she make in dollars? End with `#### <number>`.", "ans": 990},
    {"id": "GSM_11", "q": "A deep-sea monster rises from the waters once every hundred years to feast on a ship and sate its hunger. Over three hundred years, it has consumed 847 people. Ships have been built larger over time, so each new ship has twice as many people as the last ship. How many people were on the ship the monster ate in the first hundred years? End with `#### <number>`.", "ans": 121},
    {"id": "GSM_12", "q": "Tobias is buying a new pair of shoes that costs $95. He has been saving up his allowance each month for the past three months. He gets a $5 allowance a month. He also mows lawns and shovels driveways. He charges $15 to mow a lawn and $7 to shovel. After buying the shoes, he has $15 in change. If he mows 4 lawns, how many driveways did he shovel? End with `#### <number>`.", "ans": 5},
    {"id": "GSM_13", "q": "Randy has 60 mango trees on his farm. He also has 5 less than half as many coconut trees as mango trees. How many trees does Randy have in all on his farm? End with `#### <number>`.", "ans": 85},
    {"id": "GSM_14", "q": "Jasper will serve charcuterie at his dinner party. He buys 2 pounds of cheddar cheese for $10, a pound of cream cheese that cost half the price of the cheddar cheese, and a pack of cold cuts that cost twice the price of the cheddar cheese. How much does he spend on the ingredients in dollars? End with `#### <number>`.", "ans": 35},
    {"id": "GSM_15", "q": "Joy can read 8 pages of a book in 20 minutes. How many hours will it take her to read 120 pages? End with `#### <number>`.", "ans": 5},
    {"id": "GSM_16", "q": "James creates a media empire. He creates a movie for $2000. Each DVD cost $6 to make. He sells it for 2.5 times that much. He sells 500 movies a day for 5 days a week. How much profit does he make in 20 weeks in dollars? End with `#### <number>`.", "ans": 448000},
    {"id": "GSM_17", "q": "The profit from a business transaction is shared among 2 business partners, Mike and Johnson in the ratio 2:5 respectively. If Johnson got $2500, how much will Mike have after spending some of his share on a shirt that costs $200? End with `#### <number>`.", "ans": 800},
    {"id": "GSM_18", "q": "In a truck, there are 26 pink hard hats, 15 green hard hats, and 24 yellow hard hats. If Carl takes away 4 pink hard hats, and John takes away 6 pink hard hats and twice as many green hard hats as the number of pink hard hats that he took, then calculate the total number of hard hats that remained in the truck. End with `#### <number>`.", "ans": 43},
    {"id": "GSM_19", "q": "It takes Roque two hours to walk to work and one hour to ride his bike to work. Roque walks to and from work three times a week and rides his bike to and from work twice a week. How many hours in total does he take to get to and from work a week? End with `#### <number>`.", "ans": 16},
    {"id": "GSM_20", "q": "Tim rides his bike back and forth to work for each of his 5 workdays. His work is 20 miles away. He also goes for a weekend bike ride of 200 miles. If he can bike at 25 mph how much time does he spend biking a week in hours? End with `#### <number>`.", "ans": 16},
)

FROZEN_LOOP_PROMPTS: tuple[str, ...] = (
    "Explain why Apple Silicon unified memory eliminates PCIe host-to-device transfer bottlenecks during autoregressive token decoding, comparing memory bandwidth bounds with arithmetic intensity.",
    "Write a concise architectural comparison between Multi-Head Latent Attention (MLA) and Grouped-Query Attention (GQA) for 32K context KV cache footprint.",
    "Implement an iterative Python function for topological sorting of a directed acyclic graph using Kahn's algorithm and explain how cycle detection works.",
    "Prove by contradiction that the square root of 2 is irrational, clearly labeling every algebraic step.",
    "Design a JSON schema for an industrial IoT telemetry packet containing sensor ID, monotonic timestamp, calibration status, and three-axis accelerometer readings.",
    "Summarize the thermodynamic cycle of a combined-cycle gas turbine power plant and explain why bottoming steam Rankine stages raise thermal efficiency.",
    "Write a Rust function that parses `key=value` configuration lines while ignoring `#` comments and trimming surrounding whitespace.",
    "Compare B-trees and Log-Structured Merge (LSM) trees under write-heavy versus point-read-heavy storage workloads.",
    "Explain how speculative decoding with a lightweight draft head preserves the exact target model output distribution via rejection sampling.",
    "Derive the closed-form sum of a finite geometric series and state the convergence condition as the number of terms approaches infinity.",
    "Write a SQL query using window functions to compute a 7-day rolling revenue average and rank top-3 products per region.",
    "Describe how TCP congestion control transitions between slow start, congestion avoidance, and fast recovery upon triple duplicate acknowledgments.",
    "Explain the difference between bfloat16 and IEEE 754 float16 exponent/mantissa layouts and when float16 clamping is required.",
    "Write a clean TypeScript generic debounce utility function with TypeScript type annotations and cancellation support.",
    "Outline the biochemical role of CRISPR-Cas9 guide RNA seed sequences in recognizing protospacer adjacent motifs.",
    "Explain how RoPE (Rotary Position Embedding) encodes relative token distances via complex plane rotations of query and key vectors.",
    "Write a C++20 function that merges two sorted `std::vector<int>` sequences in linear time without extra reallocations.",
    "Analyze why per-group symmetric/affine 4-bit weight quantization (group_size=64) outperforms per-tensor quantization on outlier channels.",
    "Describe the Raft consensus protocol leader election timer randomization and why split votes resolve quickly.",
    "用简明严谨的中文解释为什么零换页（Zero-Swap）是评估本地大模型真实可用吞吐量的硬性物理红线。",
)

FROZEN_MEDIA_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "id": "p1_typography",
        "kind": "typography",
        "prompt": "Photorealistic courtyard cafe at dusk with a crisp wooden signboard reading 'Model2Metal Lab', warm Edison bulbs, rain-slick cobblestones, 35mm lens.",
    },
    {
        "id": "p2_lighting",
        "kind": "lighting",
        "prompt": "Precision anodized aluminum workbench inside a Swiss optics laboratory, dramatic caustic light refracting through a glass prism onto brushed metal, macro photography.",
    },
    {
        "id": "p3_geometry",
        "kind": "geometry",
        "prompt": "Architectural portrait of an artisan watchmaker inspecting brass gear trains by a sunlit atelier window, sharp geometric symmetry, natural skin texture, 50mm f/1.8.",
    },
)


# ---------------------------------------------------------------------------
# v2.0 Probe Evaluators & Live Endpoint Helpers (100% Backward Compatible)
# ---------------------------------------------------------------------------


def _strip_reasoning_blocks(text: str) -> str:
    """Strip `<think>...</think>`, `<thought>...</thought>`, and `<|thought|>...` blocks from model output."""
    txt = str(text or "").strip()
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S | re.I)
    txt = re.sub(r"<thought>.*?</thought>", "", txt, flags=re.S | re.I)
    txt = re.sub(r"<\|thought\|>.*?(?:<\|answer\|>|<\|thought\|>)", "", txt, flags=re.S | re.I)
    if "<|answer|>" in txt:
        txt = txt.split("<|answer|>", 1)[-1]
    return txt.strip()


def extract_python_code(completion: str) -> str:
    """Extract executable Python source from markdown fences or raw function output."""
    txt = _strip_reasoning_blocks(completion)
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", txt, flags=re.S | re.I)
    if fenced:
        for block in fenced:
            if "def " in block:
                return block.strip()
        return fenced[-1].strip()
    m_code = re.search(
        r"(?:^|\n)((?:from\s+\S+\s+import\s+.*\n|import\s+\S+.*\n)*def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(.*)",
        txt,
        flags=re.S,
    )
    if m_code:
        return m_code.group(1).strip()
    return txt


def evaluate_humaneval_completion(probe: dict[str, str], completion: str, timeout_s: float = 3.0) -> bool:
    """Execute candidate Python solution against the probe's unit assertions in a clean subprocess."""
    code = extract_python_code(completion)
    if not code or f"def {probe['entry_point']}" not in code:
        return False
    harness = f"from typing import *\nimport math\nimport collections\n\n{code}\n\n{probe['test']}\nprint('M2M_HE_OK')\n"
    try:
        res = subprocess.run(
            [sys.executable, "-I", "-c", harness],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return res.returncode == 0 and "M2M_HE_OK" in res.stdout
    except Exception:
        return False


def evaluate_gsm8k_completion(probe: dict[str, Any], completion: str) -> bool:
    """Extract final numeric answer from GSM8K completion and verify exact match."""
    txt = _strip_reasoning_blocks(completion)
    if not txt:
        return False
    target = float(probe["ans"])
    for pat in (
        r"####\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?)",
        r"\\boxed\{\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?)\s*\}",
        r"(?:final answer|answer is|total is)\s*[:=]?\s*\$?\s*([+-]?\d[\d,]*(?:\.\d+)?)",
    ):
        matches = re.findall(pat, txt, flags=re.I)
        if matches:
            val = float(matches[-1].replace(",", ""))
            return abs(val - target) < 1e-3
    all_nums = re.findall(r"[+-]?\d[\d,]*(?:\.\d+)?", txt)
    if not all_nums:
        return False
    val = float(all_nums[-1].replace(",", ""))
    return abs(val - target) < 1e-3


def compute_retention_pct(cand_pass_pct: float, ref_pass_pct: float) -> float:
    """Compute v2.0 capability retention `%` relative to higher-precision reference (`[0.0, 100.0]`)."""
    if ref_pass_pct <= 0.0:
        return 0.0
    return round(min(100.0, max(0.0, (cand_pass_pct / ref_pass_pct) * 100.0)), 1)


def build_three_needle_prompt(target_tokens: int, chars_per_token: float = 3.85) -> tuple[str, tuple[str, str, str]]:
    """Construct a deterministic `16K` or `32K` multi-needle haystack prompt with 3 planted passkeys."""
    tag = "16K" if target_tokens <= 20000 else "32K"
    needles = (
        f"M2M-{tag}-ALPHA-7391",
        f"M2M-{tag}-BETA-4826",
        f"M2M-{tag}-GAMMA-9154",
    )
    needle_sentences = (
        f"\n[Telemetry Calibration Note Alpha]: The verified Silicon Gate Alpha registry code is {needles[0]}.\n",
        f"\n[Telemetry Calibration Note Beta]: The verified Silicon Gate Beta registry code is {needles[1]}.\n",
        f"\n[Telemetry Calibration Note Gamma]: The verified Silicon Gate Gamma registry code is {needles[2]}.\n",
    )
    filler_blocks = [
        (
            f"Section {i}: Apple Silicon unified memory controllers schedule cache-coherent read requests across "
            f"16-byte aligned lines while Metal command encoders pipeline tiled matrix-multiply kernels and page-table "
            f"walkers verify zero-swap residency across heterogeneous GPU threadgroups.\n"
        )
        for i in range(1, 2400)
    ]
    target_chars = max(2400, int((target_tokens - 140) * chars_per_token))
    haystack_parts: list[str] = []
    acc = 0
    idx = 0
    while acc < target_chars:
        blk = filler_blocks[idx % len(filler_blocks)]
        haystack_parts.append(blk)
        acc += len(blk)
        idx += 1
    total_blocks = len(haystack_parts)
    pos_a = max(1, int(total_blocks * 0.15))
    pos_b = max(pos_a + 1, int(total_blocks * 0.52))
    pos_c = max(pos_b + 1, min(total_blocks - 1, int(total_blocks * 0.86)))
    haystack_parts.insert(pos_c, needle_sentences[2])
    haystack_parts.insert(pos_b, needle_sentences[1])
    haystack_parts.insert(pos_a, needle_sentences[0])

    question = (
        "\nBased strictly on the technical notes above, list the exact three Silicon Gate registry codes "
        "(Alpha, Beta, and Gamma) in order, separated by commas."
    )
    return "".join(haystack_parts) + question, needles


def evaluate_three_needle_response(needles: tuple[str, ...], response_text: str) -> dict[str, Any]:
    """Count exact passkey hits across the 3 planted needles."""
    txt = str(response_text or "")
    hits = [n for n in needles if n in txt]
    pct = round((len(hits) / max(1, len(needles))) * 100.0, 1)
    return {"hits": len(hits), "total": len(needles), "pct": pct}


def query_openai_chat(
    api_url: str,
    model_id: str,
    prompt: str,
    *,
    api_key: str = "m2m-local-bench",
    max_tokens: int = 512,
    temperature: float = 0.0,
    timeout_s: float = 180.0,
    disable_thinking: bool = True,
) -> str:
    """Query an OpenAI-compatible `/v1/chat/completions` endpoint using stdlib `urllib.request`."""
    import urllib.request

    url = api_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        if url.endswith("/v1"):
            url = f"{url}/chat/completions"
        else:
            url = f"{url}/v1/chat/completions"

    payload: dict[str, Any] = {
        "model": model_id,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if disable_thinking:
        payload["chat_template_kwargs"] = {"enable_thinking": False}

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8", errors="replace"))
    choices = body.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = str(msg.get("content") or "").strip()
    if not content and msg.get("reasoning_content"):
        content = str(msg["reasoning_content"]).strip()
    return content


def run_openai_capability_and_loop_probes(
    api_url: str,
    model_id: str,
    *,
    api_key: str = "m2m-local-bench",
    max_tokens_code: int = 512,
    max_tokens_math: int = 512,
    max_tokens_loop: int = 384,
    run_needles: bool = False,
    chars_per_token: float = 3.85,
    disable_thinking: bool = True,
) -> dict[str, Any]:
    """Run frozen v2.0 HumanEval-16, GSM8K-20, 20-prompt loop probe, and optional 16K/32K 3-Needle retrieval."""
    he_hits = 0
    for probe in FROZEN_HUMANEVAL_PROBES:
        out = query_openai_chat(
            api_url,
            model_id,
            probe["prompt"],
            api_key=api_key,
            max_tokens=max_tokens_code,
            temperature=0.0,
            disable_thinking=disable_thinking,
        )
        if evaluate_humaneval_completion(probe, out):
            he_hits += 1
    he_pct = round((he_hits / len(FROZEN_HUMANEVAL_PROBES)) * 100.0, 1)

    gsm_hits = 0
    for probe in FROZEN_GSM8K_PROBES:
        out = query_openai_chat(
            api_url,
            model_id,
            probe["q"],
            api_key=api_key,
            max_tokens=max_tokens_math,
            temperature=0.0,
            disable_thinking=disable_thinking,
        )
        if evaluate_gsm8k_completion(probe, out):
            gsm_hits += 1
    gsm_pct = round((gsm_hits / len(FROZEN_GSM8K_PROBES)) * 100.0, 1)

    loop_outputs: list[str] = []
    for lp in FROZEN_LOOP_PROMPTS:
        out = query_openai_chat(
            api_url,
            model_id,
            lp,
            api_key=api_key,
            max_tokens=max_tokens_loop,
            temperature=0.0,
            disable_thinking=disable_thinking,
        )
        loop_outputs.append(out)
    loop_rate = compute_corpus_loop_rate(loop_outputs)

    result: dict[str, Any] = {
        "humaneval_hits": he_hits,
        "humaneval_total": len(FROZEN_HUMANEVAL_PROBES),
        "humaneval_pass_pct": he_pct,
        "gsm8k_hits": gsm_hits,
        "gsm8k_total": len(FROZEN_GSM8K_PROBES),
        "gsm8k_pass_pct": gsm_pct,
        "loop_prompts_total": len(FROZEN_LOOP_PROMPTS),
        "ngram_loop_rate": loop_rate,
    }

    if run_needles:
        for ctx_tok, key in ((16384, "needle_16k_pct"), (32768, "needle_32k_pct")):
            prompt_n, needles = build_three_needle_prompt(ctx_tok, chars_per_token=chars_per_token)
            resp_n = query_openai_chat(
                api_url,
                model_id,
                prompt_n,
                api_key=api_key,
                max_tokens=160,
                temperature=0.0,
                timeout_s=300.0,
                disable_thinking=disable_thinking,
            )
            result[key] = evaluate_three_needle_response(needles, resp_n)["pct"]

    return result


def run_gguf_perplexity_and_kld(
    llama_bin_dir: Path,
    model_gguf: Path,
    work_dir: Path,
    *,
    ctx_size: int = 192,
    chunks: int = 2,
    kv_type: str = "f16",
    save_kld_base_prefix: str = "",
    kld_base_prefix: str = "",
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Run v2.0 `llama-perplexity` on frozen WikiText-2 & Code corpora with optional exact logit KLD."""
    try:
        return _run_gguf_perplexity_and_kld_impl(
            llama_bin_dir,
            model_gguf,
            work_dir,
            wiki_corpus=FROZEN_WIKI_CORPUS,
            code_corpus=FROZEN_CODE_CORPUS,
            ctx_size=ctx_size,
            chunks=chunks,
            kv_type=kv_type,
            save_kld_base_prefix=save_kld_base_prefix,
            kld_base_prefix=kld_base_prefix,
            extra_args=extra_args,
        )
    except RuntimeError as exc:
        raise RuntimeError(sanitize_text(str(exc))) from exc


# ---------------------------------------------------------------------------
# v2.0 CLI Handlers
# ---------------------------------------------------------------------------


def _write_out_json(out_json: str, obj: Any) -> None:
    if out_json:
        out_p = Path(out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def _cmd_dump_corpora(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "wiki_frozen.txt").write_text(FROZEN_WIKI_CORPUS + "\n", encoding="utf-8")
    (out_dir / "code_frozen.txt").write_text(FROZEN_CODE_CORPUS + "\n", encoding="utf-8")
    (out_dir / "probes_frozen.json").write_text(
        json.dumps(
            {
                "humaneval": list(FROZEN_HUMANEVAL_PROBES),
                "gsm8k": list(FROZEN_GSM8K_PROBES),
                "loop_prompts": list(FROZEN_LOOP_PROMPTS),
                "media_prompts": list(FROZEN_MEDIA_PROMPTS),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"status": "ok", "out_dir": sanitize_text(str(out_dir))}))
    return 0


def _cmd_eval_openai(args: argparse.Namespace) -> int:
    res = run_openai_capability_and_loop_probes(
        args.api_url,
        args.model_id,
        api_key=args.api_key,
        run_needles=args.run_needles,
        disable_thinking=not args.allow_thinking,
    )
    clean = sanitize_telemetry_obj(res)
    _write_out_json(args.out_json, clean)
    print(json.dumps(clean, ensure_ascii=False, indent=2))
    return 0


def _cmd_eval_gguf_ppl(args: argparse.Namespace) -> int:
    res = run_gguf_perplexity_and_kld(
        Path(args.llama_bin_dir).resolve(),
        Path(args.model_gguf).resolve(),
        Path(args.work_dir).resolve(),
        ctx_size=args.ctx_size,
        chunks=args.chunks,
        kv_type=args.kv_type,
        save_kld_base_prefix=args.save_kld_base_prefix,
        kld_base_prefix=args.kld_base_prefix,
    )
    clean = sanitize_telemetry_obj(res)
    _write_out_json(args.out_json, clean)
    print(json.dumps(clean, ensure_ascii=False, indent=2))
    return 0


def _cmd_compare_media(args: argparse.Namespace) -> int:
    refs = [Path(p).resolve() for p in args.ref]
    cands = [Path(p).resolve() for p in args.cand]
    res = compare_media_files(
        refs,
        cands,
        device=args.device,
        allow_lpips_fallback=args.allow_lpips_fallback,
    )
    clean = sanitize_telemetry_obj(res)
    _write_out_json(args.out_json, clean)
    print(json.dumps(clean, ensure_ascii=False, indent=2))
    return 0


def _cmd_apply_results(args: argparse.Namespace) -> int:
    res = apply_results_to_repo(
        Path(args.results_json).resolve(),
        Path(args.repo_root).resolve(),
        strict_v21=bool(getattr(args, "strict_v21", False)),
    )
    print(json.dumps(sanitize_telemetry_obj(res), ensure_ascii=False, indent=2))
    cov = res["coverage"]
    if (
        res["validation_errors"]
        or cov["floor_errors"]
        or cov["gate2_missing"]
        or cov["tier_mismatches"]
        or cov["cross_engine_modifier_collisions"]
        or (getattr(args, "strict_v21", False) and cov.get("v21_noncompliant"))
    ):
        return 1
    return 0


def _cmd_audit_coverage(args: argparse.Namespace) -> int:
    cov = audit_repo_quant_quality_coverage(
        Path(args.repo_root).resolve(),
        strict_v21=bool(args.strict_v21),
    )
    print(json.dumps(sanitize_telemetry_obj(cov), ensure_ascii=False, indent=2))
    if (args.strict or args.strict_v21) and (
        cov["floor_errors"]
        or cov["gate2_missing"]
        or cov["tier_mismatches"]
        or cov["cross_engine_modifier_collisions"]
        or (args.strict_v21 and cov.get("v21_noncompliant"))
    ):
        return 1
    return 0


# ---------------------------------------------------------------------------
# v2.1 CLI Handlers (Lazy Imports for Standalone Cleanliness)
# ---------------------------------------------------------------------------


def _resolve_suite_dir(suite_dir_arg: str | None) -> Path:
    if suite_dir_arg:
        return Path(suite_dir_arg).resolve()
    from scripts.quality_eval.manifest import find_default_suite_dir  # type: ignore[import-not-found]

    found = find_default_suite_dir()
    if found is None:
        raise FileNotFoundError("M2M-QSuite v2.1 directory not found; pass --suite-dir or set M2M_QSUITE_DIR")
    return found


def _cmd_verify_suite(args: argparse.Namespace) -> int:
    from scripts.quality_eval.manifest import verify_suite_dir  # type: ignore[import-not-found]

    sdir = _resolve_suite_dir(args.suite_dir)
    res = verify_suite_dir(sdir, strict=not args.no_strict)
    clean = sanitize_telemetry_obj(res)
    _write_out_json(args.out_json, clean)
    print(json.dumps(clean, ensure_ascii=False, indent=2))
    return 0 if bool(res.get("ok")) else 1


def _cmd_eval_suite(args: argparse.Namespace) -> int:
    from scripts.quality_eval.manifest import load_benchmark_items  # type: ignore[import-not-found]
    from scripts.quality_eval.runner_api import run_benchmark_suite  # type: ignore[import-not-found]

    sdir = _resolve_suite_dir(args.suite_dir)
    items = load_benchmark_items(sdir, dimensions=args.dimensions or None)
    api_key = (
        args.api_key
        or os.environ.get("OPENROUTER_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or "m2m-local-bench"
    )
    sig = inspect.signature(run_benchmark_suite)
    params = sig.parameters
    extra_body = json.loads(args.extra_body_json) if getattr(args, "extra_body_json", "") else None
    dim_extra_body = json.loads(args.dim_extra_body_json) if getattr(args, "dim_extra_body_json", "") else None
    _last_prog_t = [time.monotonic()]

    def _progress_cb(done: int, total: int, rec: dict[str, Any]) -> None:
        now = time.monotonic()
        if done == 1 or done == total or done % 15 == 0 or (now - _last_prog_t[0]) >= 30.0:
            _last_prog_t[0] = now
            print(
                f"[eval-suite] {done}/{total} dim={rec.get('dimension')} "
                f"id={rec.get('id')} trunc={bool(rec.get('truncated'))} "
                f"err={bool(rec.get('error'))}",
                file=sys.stderr,
                flush=True,
            )

    candidate_kwargs: dict[str, Any] = {
        "suite_dir": sdir,
        "items": items,
        "base_url": args.base_url,
        "api_url": args.base_url,
        "model": args.model,
        "model_id": args.model,
        "output_jsonl": Path(args.output_jsonl).resolve(),
        "api_key": api_key,
        "dimensions": args.dimensions or None,
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "max_tokens_hard": args.max_tokens_hard,
        "temperature": args.temperature,
        "seed": args.seed,
        "resume": not args.no_resume,
        "auto_retry_truncated": not args.no_auto_retry_truncated,
        "is_openrouter": args.openrouter or ("openrouter.ai" in str(args.base_url).lower()),
        "provider_quantizations": args.provider_quantizations or None,
        "extra_body": extra_body,
        "disable_thinking_dims": args.disable_thinking_dims or None,
        "enable_thinking_dims": getattr(args, "enable_thinking_dims", None) or None,
        "dim_extra_body": dim_extra_body,
        "timeout_s": args.timeout_s,
        "progress_callback": _progress_cb,
    }
    call_kwargs = {k: v for k, v in candidate_kwargs.items() if k in params}
    res = run_benchmark_suite(**call_kwargs)
    clean = sanitize_telemetry_obj(res)
    _write_out_json(args.out_json, clean)
    print(json.dumps(clean, ensure_ascii=False, indent=2))
    return 0


def _cmd_eval_loop(args: argparse.Namespace) -> int:
    from scripts.quality_eval.runner_api import run_loop_rate_probes  # type: ignore[import-not-found]

    api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or "m2m-local-bench"
    extra_body = json.loads(args.extra_body_json) if args.extra_body_json else None
    res = run_loop_rate_probes(
        base_url=args.base_url,
        model=args.model,
        api_key=api_key,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        seed=args.seed,
        concurrency=args.concurrency,
        timeout_s=args.timeout_s,
        extra_body=extra_body,
        output_jsonl=Path(args.output_jsonl).resolve() if args.output_jsonl else None,
    )
    clean = sanitize_telemetry_obj(res)
    _write_out_json(args.out_json, clean)
    print(json.dumps(clean, ensure_ascii=False, indent=2))
    return 0


def _cmd_eval_layer2(args: argparse.Namespace) -> int:
    from scripts.quality_eval.runner_api import run_layer2_long_context_audit  # type: ignore[import-not-found]

    sdir = _resolve_suite_dir(args.suite_dir) if args.suite_dir or args.ifeval_sample_count > 0 else None
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or "m2m-local-bench"
    extra_body = json.loads(args.extra_body_json) if args.extra_body_json else None
    res = run_layer2_long_context_audit(
        base_url=args.base_url,
        model=args.model,
        api_key=api_key,
        suite_dir=sdir,
        ifeval_sample_count=args.ifeval_sample_count,
        needle_contexts=tuple(args.needle_contexts),
        ifeval_context_tokens=args.ifeval_context_tokens,
        max_tokens_needle=args.max_tokens_needle,
        max_tokens_ifeval=args.max_tokens_ifeval,
        temperature=args.temperature,
        seed=args.seed,
        concurrency=args.concurrency,
        timeout_s=args.timeout_s,
        baseline_ifeval_16k_pass_pct=args.baseline_ifeval_16k_pass_pct,
        extra_body=extra_body,
    )
    clean = sanitize_telemetry_obj(res)
    _write_out_json(args.out_json, clean)
    print(json.dumps(clean, ensure_ascii=False, indent=2))
    return 0


def _cmd_eval_cross_kld(args: argparse.Namespace) -> int:
    res = eval_cross_format_mlx_vs_gguf_logits(
        args.mlx_ref_model,
        args.gguf_logits_dir,
        gguf_logits_prefix=args.gguf_logits_prefix,
        max_delta=args.max_delta,
        chat_prefix=getattr(args, "chat_prefix", "") or "",
    )
    clean = sanitize_telemetry_obj(res)
    _write_out_json(args.out_json, clean)
    print(json.dumps(clean, ensure_ascii=False, indent=2))
    return 0


def _cmd_eval_api_kld(args: argparse.Namespace) -> int:
    sdir = _resolve_suite_dir(args.suite_dir) if args.suite_dir else None
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY") or "m2m-local-bench"
    snap = collect_api_top_logprobs(
        args.base_url,
        args.model,
        suite_dir=sdir,
        probes_per_domain=args.probes_per_domain,
        prefix_chars=args.prefix_chars,
        context_tokens=args.context_tokens,
        options_count=args.options_count,
        top_logprobs=args.top_logprobs,
        mode=args.mode,
        api_key=api_key,
        timeout_s=args.timeout_s,
    )
    if args.save_snapshot_json:
        _write_out_json(args.save_snapshot_json, sanitize_telemetry_obj(snap))
    if args.ref_snapshot_json:
        ref_snap = json.loads(Path(args.ref_snapshot_json).read_text(encoding="utf-8"))
        res = eval_api_logprobs_kld_delta(ref_snap, snap)
    else:
        res = {
            "endpoint_mode": snap["endpoint_mode"],
            "n_probes": snap["n_probes"],
            "saved_snapshot": bool(args.save_snapshot_json),
        }
    clean = sanitize_telemetry_obj(res)
    _write_out_json(args.out_json, clean)
    print(json.dumps(clean, ensure_ascii=False, indent=2))
    return 0


def _cmd_score_suite(args: argparse.Namespace) -> int:
    from scripts.quality_eval.scorers import score_jsonl_predictions  # type: ignore[import-not-found]

    sdir = _resolve_suite_dir(args.suite_dir)
    res = score_jsonl_predictions(
        sdir,
        Path(args.predictions_jsonl).resolve(),
        workers=args.workers,
        dimensions=args.dimensions or None,
    )
    clean = sanitize_telemetry_obj(res)
    _write_out_json(args.out_json, clean)
    print(json.dumps(clean, ensure_ascii=False, indent=2))
    return 0


def _cmd_eval_kld(args: argparse.Namespace) -> int:
    sdir = _resolve_suite_dir(args.suite_dir) if args.suite_dir else None
    if args.backend == "gguf":
        if not args.llama_bin_dir:
            raise ValueError("--llama-bin-dir is required for --backend gguf")
        res = eval_gguf_4domain_kld(
            Path(args.llama_bin_dir).resolve(),
            Path(args.model).resolve(),
            Path(args.work_dir).resolve(),
            suite_dir=sdir,
            ref_model_gguf=Path(args.ref_model).resolve() if args.ref_model else None,
            ctx_size=args.ctx_size,
            chunks=args.chunks,
            kv_type=args.kv_type,
            save_kld_base_prefix=args.save_kld_base_prefix,
            kld_base_prefix=args.kld_base_prefix,
            save_logits_prefix=args.save_logits_prefix,
            ref_logits_prefix=args.ref_logits_prefix,
            extra_args=args.extra_arg or None,
            batch_size=args.batch_size,
            chat_prefix=args.chat_prefix,
            chat_prefix_windows=args.chat_prefix_windows,
        )
    elif args.backend == "mlx":
        res = eval_mlx_4domain_kld(
            args.model,
            ref_model_path=args.ref_model or None,
            suite_dir=sdir,
            compact_ref_dir=args.compact_ref_dir or None,
            save_compact_ref_dir=args.save_compact_ref_dir or None,
            window_size=args.window_size,
            stride=args.stride,
            top_k=args.top_k,
            chat_prefix=args.chat_prefix,
        )
    else:
        raise ValueError(f"Unsupported KLD backend: {args.backend}")

    clean = sanitize_telemetry_obj(res)
    _write_out_json(args.out_json, clean)
    print(json.dumps(clean, ensure_ascii=False, indent=2))
    return 0


def _cmd_eval_media_v21(args: argparse.Namespace) -> int:
    sdir = Path(args.suite_dir).resolve() if args.suite_dir else None
    allow_fb = not args.strict_lpips if args.strict_lpips else bool(args.allow_lpips_fallback)
    res = evaluate_media_suite(
        Path(args.ref_dir).resolve(),
        Path(args.cand_dir).resolve(),
        suite_dir=sdir,
        kind=args.kind,
        device=args.device,
        allow_lpips_fallback=allow_fb,
    )
    clean = sanitize_telemetry_obj(res)
    _write_out_json(args.out_json, clean)
    print(json.dumps(clean, ensure_ascii=False, indent=2))
    return 0 if bool(clean.get("passed")) else 1


def _cmd_summarize_v21(args: argparse.Namespace) -> int:
    cand_scores = json.loads(Path(args.cand_scores_json).read_text(encoding="utf-8"))
    ref_scores = json.loads(Path(args.ref_scores_json).read_text(encoding="utf-8")) if args.ref_scores_json else None
    kld_res = json.loads(Path(args.kld_json).read_text(encoding="utf-8")) if args.kld_json else None

    variant_meta: dict[str, Any] = {
        "precision_tier": args.precision_tier or None,
        "quantization": args.quantization or None,
        "hf_repo": args.hf_repo or None,
        "eval_engine": args.eval_engine or None,
        "ref_kind": args.ref_kind or None,
        "ref_label": args.ref_label or None,
        "ref_api_model": args.ref_api_model or None,
        "ref_date": args.ref_date or None,
        "ref_provider": args.ref_provider or None,
        "eval_mode": args.eval_mode or None,
        "eval_sampling": args.eval_sampling or None,
        "manifest_sha256": args.manifest_sha256 or None,
        "fine_tune_derivative": True if getattr(args, "fine_tune_derivative", False) else None,
        "derivative_base": getattr(args, "derivative_base", "") or None,
        "summary": args.summary or None,
    }
    variant_meta = {k: v for k, v in variant_meta.items() if v is not None}

    entry = compute_v21_variant_entry(
        cand_scores,
        ref_scores,
        variant_meta=variant_meta,
        kld_result=kld_res,
        loop_rate_pct=args.loop_rate,
        category=args.category,
    )

    if args.slug and args.variant_id:
        out_obj: dict[str, Any] = {
            "quality_eval_version": "2.1",
            "models": {
                args.slug: {
                    "category": args.category,
                    "variants": {args.variant_id: entry},
                }
            },
        }
        if args.merge and args.out_json and Path(args.out_json).is_file():
            prev = json.loads(Path(args.out_json).read_text(encoding="utf-8"))
            if isinstance(prev, dict) and isinstance(prev.get("models"), dict):
                models_map = dict(prev["models"])
                m_entry = dict(models_map.get(args.slug) or {"category": args.category, "variants": {}})
                m_entry.setdefault("category", args.category)
                v_map = dict(m_entry.get("variants") or {})
                v_map[args.variant_id] = entry
                m_entry["variants"] = v_map
                models_map[args.slug] = m_entry
                out_obj = {**prev, "quality_eval_version": "2.1", "models": models_map}
    else:
        out_obj = entry

    clean = sanitize_telemetry_obj(out_obj)
    assert_clean_public_payload(clean, label="summarize-v21")
    _write_out_json(args.out_json, clean)
    print(json.dumps(clean, ensure_ascii=False, indent=2))
    return 0


# ---------------------------------------------------------------------------
# CLI Argument Parser & Entrypoint
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Model2Metal Two-Layer Weight & Runtime Fidelity Evaluation Suite (v2.0 + v2.1)."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # --- v2.0 Subcommands ---
    p_dump = sub.add_parser(
        "dump-corpora",
        help="Write frozen v2.0 WikiText-2, Code, HumanEval, GSM8K, Loop, and Media corpora to disk.",
    )
    p_dump.add_argument("--out-dir", default=str(Path(tempfile.gettempdir()) / "m2m_qq_corpora"))
    p_dump.set_defaults(func=_cmd_dump_corpora)

    p_oai = sub.add_parser(
        "eval-openai",
        help="Run frozen v2.0 HumanEval, GSM8K, 20-prompt loop, and 16K/32K 3-Needle probes against an OpenAI endpoint.",
    )
    p_oai.add_argument("--api-url", required=True)
    p_oai.add_argument("--model-id", required=True)
    p_oai.add_argument("--api-key", default="m2m-local-bench")
    p_oai.add_argument("--run-needles", action="store_true")
    p_oai.add_argument("--allow-thinking", action="store_true")
    p_oai.add_argument("--out-json", default="")
    p_oai.set_defaults(func=_cmd_eval_openai)

    p_gguf = sub.add_parser(
        "eval-gguf-ppl",
        help="Run v2.0 llama-perplexity + KLD on frozen WikiText-2 and Code corpora.",
    )
    p_gguf.add_argument("--llama-bin-dir", required=True)
    p_gguf.add_argument("--model-gguf", required=True)
    p_gguf.add_argument("--work-dir", default=str(Path(tempfile.gettempdir()) / "m2m_qq_work"))
    p_gguf.add_argument("--ctx-size", type=int, default=512)
    p_gguf.add_argument("--chunks", type=int, default=3)
    p_gguf.add_argument("--kv-type", default="f16")
    p_gguf.add_argument("--save-kld-base-prefix", default="")
    p_gguf.add_argument("--kld-base-prefix", default="")
    p_gguf.add_argument("--out-json", default="")
    p_gguf.set_defaults(func=_cmd_eval_gguf_ppl)

    p_med = sub.add_parser(
        "compare-media",
        help="Compute v2.0 SSIM & LPIPS between aligned reference and candidate renders.",
    )
    p_med.add_argument("--ref", nargs="+", required=True)
    p_med.add_argument("--cand", nargs="+", required=True)
    p_med.add_argument("--device", default="cpu")
    p_med.add_argument("--allow-lpips-fallback", action="store_true")
    p_med.add_argument("--out-json", default="")
    p_med.set_defaults(func=_cmd_compare_media)

    p_apply = sub.add_parser(
        "apply-results",
        help="Sanitize, validate, and atomically apply measured quant_quality JSON into models/*/*/meta.yaml.",
    )
    p_apply.add_argument("--results-json", required=True, help="Path to sanitized quant_quality results JSON")
    p_apply.add_argument("--repo-root", default=str(REPO_ROOT), help="Target Model2Metal repository root")
    p_apply.add_argument("--strict-v21", action="store_true", help="Require all active profiles to be v2.1 compliant")
    p_apply.set_defaults(func=_cmd_apply_results)

    p_audit = sub.add_parser(
        "audit-coverage",
        help="Audit resolve_profile_quant_quality and Gate 2 coverage across all models/profiles.",
    )
    p_audit.add_argument("--repo-root", default=str(REPO_ROOT), help="Target Model2Metal repository root")
    p_audit.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any Gate 2 profile is unresolved or violates floors",
    )
    p_audit.add_argument(
        "--strict-v21",
        action="store_true",
        help="Exit non-zero if any active profile lacks a v2.1 non-proxy variant or violates floors",
    )
    p_audit.set_defaults(func=_cmd_audit_coverage)

    # --- v2.1 Subcommands ---
    p_verify = sub.add_parser(
        "verify-suite",
        help="Verify frozen M2M-QSuite v2.1 SHA-256 digests and item counts.",
    )
    p_verify.add_argument("--suite-dir", default="", help="Path to m2m_qsuite_v21 directory")
    p_verify.add_argument("--no-strict", action="store_true", help="Do not fail on extra/partial check warnings")
    p_verify.add_argument("--out-json", default="")
    p_verify.set_defaults(func=_cmd_verify_suite)

    p_suite = sub.add_parser(
        "eval-suite",
        help="Run concurrent M2M-QSuite v2.1 841-prompt inference with JSONL resume and OpenRouter FP8/BF16 pinning.",
    )
    p_suite.add_argument("--base-url", "--api-url", dest="base_url", required=True)
    p_suite.add_argument("--model", "--model-id", dest="model", required=True)
    p_suite.add_argument("--output-jsonl", required=True)
    p_suite.add_argument("--suite-dir", default="")
    p_suite.add_argument("--dimensions", nargs="+", choices=["code", "tool", "reason", "instruct"])
    p_suite.add_argument("--api-key", default="")
    p_suite.add_argument("--concurrency", type=int, default=4)
    p_suite.add_argument("--max-tokens", type=int, default=None)
    p_suite.add_argument("--max-tokens-hard", type=int, default=32768)
    p_suite.add_argument("--disable-thinking-dims", nargs="*", choices=["code", "tool", "reason", "instruct"], default=[])
    p_suite.add_argument("--enable-thinking-dims", nargs="*", choices=["code", "tool", "reason", "instruct"], default=[])
    p_suite.add_argument("--dim-extra-body-json", default="")
    p_suite.add_argument("--temperature", type=float, default=0.0)
    p_suite.add_argument("--seed", type=int, default=42)
    p_suite.add_argument("--timeout-s", type=float, default=300.0)
    p_suite.add_argument("--no-resume", action="store_true")
    p_suite.add_argument("--no-auto-retry-truncated", action="store_true")
    p_suite.add_argument("--openrouter", action="store_true")
    p_suite.add_argument("--provider-quantizations", nargs="+", default=[])
    p_suite.add_argument("--extra-body-json", default="")
    p_suite.add_argument("--out-json", default="")
    p_suite.set_defaults(func=_cmd_eval_suite)

    p_loop = sub.add_parser(
        "eval-loop",
        help="Run 20-prompt long-generation n-gram repetition loop probes against an OpenAI endpoint.",
    )
    p_loop.add_argument("--base-url", "--api-url", dest="base_url", required=True)
    p_loop.add_argument("--model", "--model-id", dest="model", required=True)
    p_loop.add_argument("--api-key", default="")
    p_loop.add_argument("--max-tokens", type=int, default=512)
    p_loop.add_argument("--temperature", type=float, default=0.0)
    p_loop.add_argument("--seed", type=int, default=42)
    p_loop.add_argument("--concurrency", type=int, default=4)
    p_loop.add_argument("--timeout-s", type=float, default=180.0)
    p_loop.add_argument("--extra-body-json", default="")
    p_loop.add_argument("--output-jsonl", default="")
    p_loop.add_argument("--out-json", default="")
    p_loop.set_defaults(func=_cmd_eval_loop)

    p_l2 = sub.add_parser(
        "eval-layer2",
        help="Run Layer 2 long-context audit: 16K/32K 3-Needle + 20-item 16K IFEval.",
    )
    p_l2.add_argument("--base-url", "--api-url", dest="base_url", required=True)
    p_l2.add_argument("--model", "--model-id", dest="model", required=True)
    p_l2.add_argument("--api-key", default="")
    p_l2.add_argument("--suite-dir", default="")
    p_l2.add_argument("--ifeval-sample-count", type=int, default=20)
    p_l2.add_argument("--needle-contexts", type=int, nargs="+", default=[16384, 32768])
    p_l2.add_argument("--ifeval-context-tokens", type=int, default=16384)
    p_l2.add_argument("--max-tokens-needle", type=int, default=1024)
    p_l2.add_argument("--max-tokens-ifeval", type=int, default=4096)
    p_l2.add_argument("--temperature", type=float, default=0.0)
    p_l2.add_argument("--seed", type=int, default=42)
    p_l2.add_argument("--concurrency", type=int, default=2)
    p_l2.add_argument("--timeout-s", type=float, default=300.0)
    p_l2.add_argument("--baseline-ifeval-16k-pass-pct", type=float, default=None)
    p_l2.add_argument("--extra-body-json", default="")
    p_l2.add_argument("--out-json", default="")
    p_l2.set_defaults(func=_cmd_eval_layer2)

    p_xkld = sub.add_parser(
        "eval-cross-kld",
        help="Verify exact 4-domain cross-format Forward KLD between an MLX reference and saved GGUF logits.",
    )
    p_xkld.add_argument("--mlx-ref-model", required=True)
    p_xkld.add_argument("--gguf-logits-dir", required=True)
    p_xkld.add_argument("--gguf-logits-prefix", default="q8_0")
    p_xkld.add_argument("--max-delta", type=float, default=0.005)
    p_xkld.add_argument("--chat-prefix", "--kld-chat-prefix", dest="chat_prefix", default="")
    p_xkld.add_argument("--out-json", default="")
    p_xkld.set_defaults(func=_cmd_eval_cross_kld)

    p_akld = sub.add_parser(
        "eval-api-kld",
        help="Collect or compare OpenAI API Top-K logprobs across 4-domain frozen prefixes for Layer 2 KLD delta.",
    )
    p_akld.add_argument("--base-url", "--api-url", dest="base_url", required=True)
    p_akld.add_argument("--model", "--model-id", dest="model", required=True)
    p_akld.add_argument("--api-key", default="")
    p_akld.add_argument("--suite-dir", default="")
    p_akld.add_argument("--probes-per-domain", type=int, default=16)
    p_akld.add_argument("--prefix-chars", type=int, default=1200)
    p_akld.add_argument("--context-tokens", type=int, default=0)
    p_akld.add_argument("--options-count", type=int, default=16)
    p_akld.add_argument("--top-logprobs", type=int, default=20)
    p_akld.add_argument("--mode", choices=["auto", "judgments", "logprobs"], default="auto")
    p_akld.add_argument("--timeout-s", type=float, default=180.0)
    p_akld.add_argument("--save-snapshot-json", default="")
    p_akld.add_argument("--ref-snapshot-json", default="")
    p_akld.add_argument("--out-json", default="")
    p_akld.set_defaults(func=_cmd_eval_api_kld)

    p_score = sub.add_parser(
        "score-suite",
        help="Score prediction JSONL across LCB sandbox, BFCL AST, MATH+GPQA, and IFEval strict checkers.",
    )
    p_score.add_argument("--predictions-jsonl", required=True)
    p_score.add_argument("--suite-dir", default="")
    p_score.add_argument("--dimensions", nargs="+", choices=["code", "tool", "reason", "instruct"])
    p_score.add_argument("--workers", type=int, default=4)
    p_score.add_argument("--out-json", default="")
    p_score.set_defaults(func=_cmd_score_suite)

    p_kld = sub.add_parser(
        "eval-kld",
        help="Run 16K 4-domain Forward KLD + Top-1 token agreement via --backend gguf|mlx.",
    )
    p_kld.add_argument("--backend", choices=["gguf", "mlx"], required=True)
    p_kld.add_argument(
        "--model",
        "--cand-model",
        dest="model",
        required=True,
        help="Candidate GGUF file or MLX checkpoint directory",
    )
    p_kld.add_argument("--ref-model", default="", help="Reference GGUF file or MLX checkpoint directory")
    p_kld.add_argument("--suite-dir", default="")
    p_kld.add_argument("--work-dir", default=str(Path(tempfile.gettempdir()) / "m2m_kld_v21_work"))
    p_kld.add_argument("--llama-bin-dir", default="", help="Directory containing llama-perplexity (gguf backend)")
    p_kld.add_argument("--ctx-size", type=int, default=2048)
    p_kld.add_argument("--chunks", type=int, default=2)
    p_kld.add_argument("--kv-type", default="f16")
    p_kld.add_argument("--save-kld-base-prefix", default="")
    p_kld.add_argument("--kld-base-prefix", default="")
    p_kld.add_argument("--save-logits-prefix", default="")
    p_kld.add_argument("--ref-logits-prefix", default="")
    p_kld.add_argument("--extra-arg", action="append", default=[], help="Extra flag passed to llama-perplexity (repeatable, e.g. --extra-arg=--ple)")
    p_kld.add_argument("--batch-size", type=int, default=None, help="Optional llama-perplexity -b logical batch size (e.g. equal to --ctx-size for n_seq=1)")
    p_kld.add_argument("--chat-prefix", "--kld-chat-prefix", dest="chat_prefix", default="", help="Optional opt-in chat turn prefix prepended per window (scores only post-prefix corpus tokens)")
    p_kld.add_argument("--chat-prefix-windows", type=int, default=4, help="Number of single-chunk chat-prefixed windows per domain (gguf backend)")
    p_kld.add_argument("--compact-ref-dir", default="")
    p_kld.add_argument("--save-compact-ref-dir", default="")
    p_kld.add_argument("--window-size", type=int, default=2048)
    p_kld.add_argument("--stride", type=int, default=2048)
    p_kld.add_argument("--top-k", type=int, default=256)
    p_kld.add_argument("--out-json", default="")
    p_kld.set_defaults(func=_cmd_eval_kld)

    p_med21 = sub.add_parser(
        "eval-media-v21",
        help="Run v2.1 10-prompt Image or 5-prompt Video SSIM + LPIPS evaluation.",
    )
    p_med21.add_argument("--ref-dir", required=True)
    p_med21.add_argument("--cand-dir", required=True)
    p_med21.add_argument("--suite-dir", default="")
    p_med21.add_argument("--kind", choices=["image", "video"], default="image")
    p_med21.add_argument("--device", default="cpu")
    p_med21.add_argument("--allow-lpips-fallback", action="store_true", default=True)
    p_med21.add_argument("--strict-lpips", action="store_true", help="Require real PyTorch AlexNet LPIPS (no fallback)")
    p_med21.add_argument("--out-json", default="")
    p_med21.set_defaults(func=_cmd_eval_media_v21)

    p_sum = sub.add_parser(
        "summarize-v21",
        help="Combine candidate/reference scores, 4-domain KLD & loop rate into sanitized v2.1 results JSON.",
    )
    p_sum.add_argument("--cand-scores-json", required=True)
    p_sum.add_argument("--ref-scores-json", default="")
    p_sum.add_argument("--kld-json", default="")
    p_sum.add_argument("--loop-rate", type=float, default=None)
    p_sum.add_argument("--slug", default="")
    p_sum.add_argument("--category", default="llm")
    p_sum.add_argument("--variant-id", default="")
    p_sum.add_argument("--precision-tier", default="")
    p_sum.add_argument("--quantization", default="")
    p_sum.add_argument("--hf-repo", default="")
    p_sum.add_argument("--eval-engine", default="")
    p_sum.add_argument("--ref-kind", default="")
    p_sum.add_argument("--ref-label", default="")
    p_sum.add_argument("--ref-api-model", default="")
    p_sum.add_argument("--ref-date", default="")
    p_sum.add_argument("--ref-provider", default="")
    p_sum.add_argument("--eval-mode", default="")
    p_sum.add_argument("--eval-sampling", default="")
    p_sum.add_argument("--manifest-sha256", default="")
    p_sum.add_argument("--fine-tune-derivative", action="store_true")
    p_sum.add_argument("--derivative-base", default="")
    p_sum.add_argument("--summary", default="")
    p_sum.add_argument("--merge", action="store_true", help="Merge into existing --out-json models map")
    p_sum.add_argument("--out-json", default="")
    p_sum.set_defaults(func=_cmd_summarize_v21)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
