"""Exercise the shared LSST/DES Nautilus driver with an analytic posterior.

The target has a Gaussian likelihood, a Gaussian one-parameter prior and
an external correlated prior. Chain scores can therefore be checked
independently: Nautilus must include the correlated factor once and must
not include the Gaussian prior twice. No CAMB solve or DES forecast runs.

To run (from the Cocoa/ folder, cocoa environment active, start_cocoa.sh
sourced):

    python -m pytest -q ./projects/des_3pcf/tests/test_nautilus_examples.py
"""

import hashlib
import importlib.util
import os
from pathlib import Path
import sys

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[3] / "external_modules/code/cosmolike_core"),
)
from shared_test_units.worker_process import run_worker
import numpy as np
import pytest
import yaml

from cocoa_hybrid_sampling import load_model, parser_for
from cobaya.input import update_info

# Load the project harness tests/cocoa_test_utils.py by path, once per
# process, under a des_3pcf-specific module name.
#
# Every Cocoa project names its harness cocoa_test_utils.py, so a plain
# "import cocoa_test_utils" could return another project's copy when one
# process runs several projects.
HARNESS_NAME = "des_3pcf_cocoa_test_utils"
if HARNESS_NAME not in sys.modules:
    harness_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "cocoa_test_utils.py",
    )
    harness_spec = importlib.util.spec_from_file_location(HARNESS_NAME, harness_path)
    sys.modules[HARNESS_NAME] = importlib.util.module_from_spec(harness_spec)
    # If the harness fails while loading, drop the half-built module so
    # every later test file reports this error, not a missing name.
    try:
        harness_spec.loader.exec_module(sys.modules[HARNESS_NAME])
    except BaseException:
        del sys.modules[HARNESS_NAME]
        raise
u = sys.modules[HARNESS_NAME]


PROJECT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "example",
    [
        "EXAMPLE_EVALUATE1.yaml",
        "EXAMPLE_EVALUATE3.yaml",
        "EXAMPLE_EVALUATE4.yaml",
        "EXAMPLE_EVALUATE2.yaml",
        "EXAMPLE_EVALUATE5.yaml",
        "EXAMPLE_EVALUATE6.yaml",
        "mcmc/EXAMPLE_EMUL2_MCMC1.yaml",
        "mcmc/EXAMPLE_EMUL2_MCMC3.yaml",
        "mcmc/EXAMPLE_EMUL2_MCMC4.yaml",
        "mcmc/EXAMPLE_EMUL2_MCMC2.yaml",
        "mcmc/EXAMPLE_EMUL2_MCMC5.yaml",
        "mcmc/EXAMPLE_EMUL2_MCMC6.yaml",
    ],
)
def test_cobaya_loads_project_likelihood_defaults(example):
    """Resolve the installed likelihood and its defaults without a prediction.

    Cobaya rejects duplicate Python/YAML defaults and unknown likelihood
    names before a model is constructed. Exercise that actual loader for
    every shipped example, including the plain evaluate entry point.

    Arguments:
      example = project YAML filename.
    Returns:
      nothing; asserts that the resolved component retains its dataset.
    """
    settings = yaml.safe_load((PROJECT / example).read_text(encoding="utf-8"))
    updated = update_info(info=settings)
    component = "des_3pcf.joint_shear"
    data_file = updated["likelihood"][component]["data_file"]
    assert (PROJECT / "data" / data_file).is_file()


# The dataset of each numbered case. Cases 1 and 2 read the real DES Y3
# measurement (plain name); cases 3-5 read simulated or synthetic data
# vectors, marked by the _sim suffix. Case 6 is case 1 with w0wa dark
# energy and reads the case-1 dataset.
DATASETS = {
    1: "des_y3_joint1.dataset",
    2: "des_y3_joint2.dataset",
    3: "des_y3_joint3_sim.dataset",
    4: "des_y3_joint4_sim.dataset",
    5: "des_y3_joint5_sim.dataset",
    6: "des_y3_joint6.dataset",
}


@pytest.mark.parametrize("number", [
    1,
    2,
    3,
    4,
])
def test_joint_likelihood_initializes_without_generating_covariance(number):
    """Prepare real measurement rows through the installed Cobaya class.

    Loading YAML alone does not exercise the native mean bindings. This
    initialization needs quadrature and xi-bin weights even when the
    covariance generator is excluded from the build. It reads the supplied
    covariance; it never computes a cosmology or a new covariance matrix.
    Case 5 needs an independently trained compression file and is separate.
    Case 1 keeps 307 rows after the DES Y3 xi scale cuts and compresses them
    to 96 (16 published MOPED modes plus the 80 Map3 rows); the others keep 480.

    The xi weights of each of the 400 xi rows (32 angular nodes per bin)
    must sum to one; rtol 2e-15 allows only the rounding of that sum.

    Arguments:
      number = the numbered case, 1 to 4.
    """
    from cobaya.likelihoods.des_3pcf.joint_shear import joint_shear
    import cosmolike_des_3pcf_interface as ci

    likelihood = joint_shear(info={"data_file": DATASETS[number]})
    assert likelihood.xi_theta.shape == (400, 32)
    np.testing.assert_allclose(
        actual=np.sum(likelihood.xi_weight, axis=1),
        desired=1.0,
        rtol=2.0e-15,
    )
    assert callable(ci.shear_power_rows)
    assert callable(ci.production.xi_from_power)
    assert callable(ci.notebook.xi_from_power)
    assert ci.get_joint_data().size == (96 if 1 == number else 480)
    likelihood.close()


@pytest.mark.parametrize("number", [
    1,
    2,
    3,
    4,
    5,
    6,
])
def test_evaluate_and_emul2_mcmc_use_the_same_science(number):
    """The EMUL2 sampler input keeps the evaluate example's data and priors.

    mcmc/EXAMPLE_EMUL2_MCMC<n>.yaml must read the dataset of
    EXAMPLE_EVALUATE<n>.yaml with use_emulator: 2, give every parameter
    with a prior there the same prior, keep its prior block and add only
    the emulmps ns cut (case 6 also the emulbaosn w and w0pwa cuts), and sample
    with mcmc into its own output.

    Arguments:
      number = the numbered case, 1 to 6.
    """
    reference = yaml.safe_load(
        (PROJECT / f"EXAMPLE_EVALUATE{number}.yaml").read_text(encoding="utf-8"),
    )
    settings = yaml.safe_load(
        (PROJECT / f"mcmc/EXAMPLE_EMUL2_MCMC{number}.yaml").read_text(encoding="utf-8"),
    )
    component = "des_3pcf.joint_shear"
    assert settings["likelihood"][component]["data_file"] == (
        reference["likelihood"][component]["data_file"])
    assert 2 == settings["likelihood"][component]["use_emulator"]
    for name, specification in reference["params"].items():
        if isinstance(specification, dict) and "prior" in specification:
            assert settings["params"][name]["prior"] == specification["prior"], name
    expected = dict(reference["prior"])
    expected["emulator_ns_cap"] = "lambda ns: 0.0 if ns <= 1.0625 else -np.inf"
    if 6 == number:
        # Case 6 (w0wa) also keeps w0 and w0 + wa inside the range where
        # the w0wa H(z) network of emulbaosn is accurate.
        expected["emulator_w_cap"] = "lambda w: 0.0 if w >= -1.35 else -np.inf"
        expected["emulator_w0pwa_cap"] = "lambda w0pwa: 0.0 if w0pwa <= -0.7 else -np.inf"
    assert settings["prior"] == expected
    assert "camb" not in settings["theory"]
    assert 2 == settings["theory"]["bihalofit"]["use_emulator"]
    assert settings["output"] == (
        f"./projects/des_3pcf/chains/EXAMPLE_EMUL2_MCMC{number}"
    )
    assert set(settings["sampler"]) == {"mcmc"}


def gaussian_loglike(
    x,  # first coordinate of the two-dimensional parameter point
    y,  # second coordinate of the two-dimensional parameter point
):
    """Return a two-dimensional unit-width Gaussian log likelihood."""
    return -0.5 * (x*x + y*y) - np.log(2.0*np.pi)


def correlated_prior(
    x,  # first coordinate of the two-dimensional parameter point
    y,  # second coordinate of the two-dimensional parameter point
):
    """Apply a known external prior along the sum of the two coordinates."""
    return -0.5 * ((x+y)/0.7)**2


def write_analytic_configuration(directory):
    """Write an actual Cobaya model with finite, independently checked scores.

    Arguments:
      directory = folder that receives analytic.yaml.
    Returns:
      the path of the written yaml.
    """
    settings = {
        "likelihood": {
            "gaussian": {
                "external": 'import_module("test_nautilus_examples").gaussian_loglike',
            },
        },
        "prior": {
            "correlated": 'import_module("test_nautilus_examples").correlated_prior',
        },
        "params": {
            "x": {
                "prior": {
                    "dist": "norm",
                    "loc": 0.0,
                    "scale": 0.8,
                },
                "latex": "x",
            },
            "y": {
                "prior": {"min": -3.0, "max": 3.0},
                "latex": "y",
            },
        },
        "sampler": {
            "evaluate": {"override": {"x": 0.2, "y": -0.1}},
        },
    }
    path = directory / "analytic.yaml"
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def analytic_configuration(tmp_path):
    """Return the analytic yaml written in this test's own folder."""
    return write_analytic_configuration(directory=tmp_path)


def run_example(
    number,  # example number selecting the sampler launcher
    configuration,  # sampler settings to pass to the example
    root,  # directory for the test sampler outputs
    options,  # additional command-line options passed to the launcher
):
    """Invoke the shared Nautilus driver, with test functions on the import path."""
    environment = dict(os.environ)
    environment["PYTHONPATH"] = os.pathsep.join(
        [
            str(PROJECT / "tests"),
            str(PROJECT / "scripts"),
            environment.get("PYTHONPATH", ""),
        ],
    )
    environment["OMP_NUM_THREADS"] = "1"
    # OMP_THREAD_LIMIT caps any team a loaded library starts on its own;
    # 6 keeps a stray team small while leaving headroom above the one
    # requested worker.
    environment["OMP_THREAD_LIMIT"] = "6"
    u.serial_blas(environment)
    # The project's launchers are EMUL2 ones and refuse a model without
    # use_emulator: 2, so the shared driver runs here in its
    # physical-theory mode (hybrid=False) on the analytic yaml.
    core = PROJECT.parents[1] / "external_modules/code/cosmolike_core"
    code = (f"import sys; sys.path.insert(0, {str(core)!r}); "
            "from cocoa_hybrid_sampling import run; "
            f"run(mode='nautilus', project={str(PROJECT)!r}, example={number}, "
            "hybrid=False)")
    arguments = [
        sys.executable,
        "-B",
        "-c",
        code,
        "--input",
        str(configuration),
        "--root",
        str(root),
    ]
    arguments.extend(options)
    return run_worker(
        args=arguments,
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_hybrid_default_keeps_emulator_restrictions(analytic_configuration):
    """Physical opt-in must not relax the LSST hybrid default."""
    args = parser_for(
        mode="nautilus",
        project=PROJECT,
        example=2,
    ).parse_args([])
    assert "EXAMPLE_EMUL2_EVALUATE2.yaml" == args.input.name
    assert "EXAMPLE_EMUL2_NAUTILUS2" == args.outroot
    with pytest.raises(ValueError, match="use_emulator: 2"):
        load_model(filename=analytic_configuration)


@pytest.mark.parametrize("number", [
    1,
    2,
    3,
    4,
    5,
    6,
])
def test_each_launcher_uses_shared_check(
    number,  # example number selecting the sampler launcher
    analytic_configuration,  # sampler configuration for the analytic likelihood test
    tmp_path,  # temporary directory owned by this test
):
    """The EMUL2 launchers bind run() to their case; --check leaves no chain.

    Each of mcmc/EXAMPLE_EMUL2_NAUTILUS<n>.py, min/EXAMPLE_EMUL2_MINIMIZE<n>.py
    and prof/EXAMPLE_EMUL2_PROFILE<n>.py must call run() with its mode,
    example=n and mcmc_config=True (read from the file's syntax tree, so no
    emulator loads). The shared driver's --check then runs on the analytic
    yaml and must write nothing.
    """
    import ast

    for (
        folder,
        mode,
        name,
    ) in (
        (
            "mcmc",
            "nautilus",
            "NAUTILUS",
        ),
        (
            "min",
            "minimize",
            "MINIMIZE",
        ),
        (
            "prof",
            "profile",
            "PROFILE",
        ),
    ):
        path = PROJECT / folder / f"EXAMPLE_EMUL2_{name}{number}.py"
        calls = [
            node
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
            if isinstance(node, ast.Call) and "run" == getattr(
                node.func,
                "id",
                None,
            )
        ]
        assert 1 == len(calls), path.name
        keywords = {item.arg: item.value for item in calls[0].keywords}
        assert ast.literal_eval(keywords["mode"]) == mode, path.name
        assert ast.literal_eval(keywords["example"]) == number, path.name
        assert ast.literal_eval(keywords["mcmc_config"]) is True, path.name
        args = parser_for(
            mode=mode,
            project=PROJECT,
            example=number,
            mcmc_config=True,
        ).parse_args([])
        assert args.input == PROJECT / f"mcmc/EXAMPLE_EMUL2_MCMC{number}.yaml"
        assert args.input.is_file()
    result = run_example(
        number=number,
        configuration=analytic_configuration,
        root=tmp_path,
        options=["--check"],
    )
    assert 0 == result.returncode, result.stdout + result.stderr
    assert "Sampled parameter order:" in result.stdout
    assert "log likelihood=" in result.stdout
    assert not (tmp_path / "chains").exists()


# Nautilus settings of the one analytic sample both tests below read.
SAMPLE_OPTIONS = [
    "--nlive",
    "40",
    "--nnetworks",
    "1",
    "--neff",
    "50",
    "--maxfeval",
    "4000",
    "--flive",
    "0.05",
    "--seed",
    "42",
    "--outroot",
    "analytic",
]


@pytest.fixture(scope="module")
def analytic_sample(tmp_path_factory):
    """Run Nautilus once on the analytic yaml; return (yaml, output root)."""
    root = tmp_path_factory.mktemp("analytic_sample")
    configuration = write_analytic_configuration(directory=root)
    result = run_example(
        number=1,
        configuration=configuration,
        root=root,
        options=SAMPLE_OPTIONS,
    )
    assert 0 == result.returncode, result.stdout + result.stderr
    return configuration, root


def test_sample_scores_match_the_analytic_posterior(analytic_sample):
    """Check real Nautilus output against the analytic score."""
    unused, root = analytic_sample
    prefix = root / "chains" / "analytic"
    record = yaml.safe_load(prefix.with_suffix(".yaml").read_text())
    assert 0 < record["posterior_samples"], record
    chain = np.loadtxt(fname=str(prefix) + ".1.txt")
    x = chain[:, 2]
    y = chain[:, 3]
    expected = gaussian_loglike(x=x, y=y) + correlated_prior(x=x, y=y)
    np.testing.assert_allclose(
        actual=-chain[:, 1],
        desired=expected,
        atol=2.0e-14,
    )


def test_existing_output_is_not_overwritten(analytic_sample):
    """A second run with the same --outroot must stop and change no file."""
    configuration, root = analytic_sample
    prefix = root / "chains" / "analytic"
    before = {}
    for path in prefix.parent.iterdir():
        before[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    repeated = run_example(
        number=1,
        configuration=configuration,
        root=root,
        options=SAMPLE_OPTIONS,
    )
    output = repeated.stdout + repeated.stderr
    assert 0 != repeated.returncode, output
    assert "select a new --outroot" in output, output
    after = {}
    for path in prefix.parent.iterdir():
        after[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert after == before
