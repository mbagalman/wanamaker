# Privacy and Data Handling

When you run Wanamaker locally, its core commands process your CSVs and
generate reports on your machine. They make no network calls and collect
no telemetry. Installation may require internet access.

**Colab is a hosted environment.** Files you upload there are processed
on Google infrastructure. Use the bundled example in Colab and keep
confidential data in an approved environment.

## Files Written to Disk

Wanamaker saves runs under `.wanamaker/` in the current project by default.
Reports can contain commercially sensitive figures. Check them before sharing
and keep run directories out of public repositories. Dependencies such as
PyTensor can also create [local caches](../installation.md#where-files-are-written).

The directory layout for run artifacts is as follows:

```text
.wanamaker/
+-- runs/
    +-- <run_id>/
        +-- manifest.json       # run_fingerprint, seed, engine, schema versions, skip_validation flag
        +-- config.yaml         # snapshot of the run config
        +-- data_hash.txt       # SHA-256 of the input CSV
        +-- posterior.nc        # posterior draws (engine-native format, e.g. NetCDF via ArviZ)
        +-- summary.json        # PosteriorSummary (versioned envelope)
        +-- trust_card.json     # TrustCard (versioned envelope; persisted for auditability)
        +-- refresh_diff.json   # RefreshDiff vs. prior run (present only on refresh; versioned envelope)
        +-- timestamp.txt       # ISO-8601 UTC fit timestamp
        +-- engine.txt          # engine name + version
```

### Configuring an Alternate Artifact Directory

If you need to store artifacts elsewhere (for example, on a different drive or within an agency-specific client folder), you can configure an alternate directory. This can be done by specifying `artifact_dir` in the run configuration (`config.run.artifact_dir`) or by passing the appropriate command-line interface (CLI) flag when executing a run.

## Windows Security Prompts

Wanamaker compiles code on your computer while fitting a model. Windows
Security may ask to send some of these files to Microsoft. They can contain
summary figures from your data, such as average revenue and typical channel
spend, and the name of your project folder. We recommend choosing **Dismiss**.

By default, Windows can also
[send some file types without asking](https://learn.microsoft.com/en-us/defender-endpoint/cloud-protection-microsoft-antivirus-sample-submission).
If your data is confidential, review **Automatic sample submission** in
Windows Security (**Virus & threat protection > Manage settings**), or ask
your IT department, before fitting. Turning it off reduces protection for the
whole computer.

These files stay in `%LOCALAPPDATA%\PyTensor` after you delete a run. Avoid
putting confidential names in project folder names.

## Working with multiple clients

Use separate project directories for each client and restrict access to the
input files, model runs, and exported reports. Check whether your working
directory syncs to a cloud service or shared drive. Wanamaker does not
manage file permissions or control how other software copies these files.

## Air-Gapped Environments

Prepare the installation on an internet-connected machine first.

- **Docker** — [Build the image](../installation.md#docker), transfer it
  with `docker save` and `docker load`, then mount your project directory.
- **Python** — Download the wheel and all dependencies for the target
  platform and Python version. Transfer the files and install from that
  local directory with `python -m pip install --no-index --find-links ./wheels --pre wanamaker`.

Once installed, the core commands can run offline.
