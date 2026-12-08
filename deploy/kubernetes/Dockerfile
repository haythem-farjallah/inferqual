FROM python:3.12-slim
ARG INFERQUAL_GIT_COMMIT=""
ARG INFERQUAL_GIT_DIRTY="false"
ENV INFERQUAL_GIT_COMMIT=${INFERQUAL_GIT_COMMIT}
ENV INFERQUAL_GIT_DIRTY=${INFERQUAL_GIT_DIRTY}
WORKDIR /app
RUN pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir numpy==2.2.6
COPY benchmarks/ benchmarks/
COPY scripts/job-report.py scripts/job-report.py
USER 65532:65532
ENTRYPOINT ["python", "/app/scripts/job-report.py"]
