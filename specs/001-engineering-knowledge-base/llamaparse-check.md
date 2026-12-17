# LlamaParse 10-diagram check

Judge each description: relationships explained, or labels only?

## Google Cloud: GKE inference reference architecture
https://storage.googleapis.com/gweb-cloudblog-publish/images/architecture_xZPaLzq.max-2200x2200.png
_1983 chars, 47s_

**GKE Inference reference architecture**

```mermaid
graph LR
  subgraph GC["Google Cloud"]
    subgraph GKE["GKE Gateway"]
      Endpoints["<b>Endpoints</b><br/>Cloud Endpoints"]
      GatewayCertificate["<b>Gateway Certificate</b><br/>Managed SSL Certificate"]
      Gateway["<b>Gateway</b><br/>Cloud Load Balancer<br/>Inference Gateway"]
      IAP["<b>Identity-Aware Proxy (IAP)</b><br/>Identity-Aware Proxy"]
    end

    subgraph VPC["VPC"]
      Router["<b>Router</b><br/>Cloud Router<br/>Google API direct connectivity"]

      subgraph Subnet["Subnet"]
        NAT["<b>NAT Gateway</b><br/>Cloud NAT"]

        subgraph Cluster["GKE Standard Cluster (Private)"]
          subgraph NodePools["Node Pools"]
            CustomClasses["<b>custom compute classes</b><br/>GKE Node Pool (NAP)<br/>cpu-n4-s-8<br/>gpu-a100-40gb-x2<br/>gpu-a100-80gb-x1<br/>gpu-h100-80gb-x1<br/>gpu-h100-80gb-x4<br/>gpu-h100-80gb-x8<br/>gpu-h200-141gb-x8<br/>gpu-l4-24gb-x8<br/>tpu-v4-2x2x4<br/>tpu-v5e-2x2<br/>tpu-v5e-2x4<br/>tpu-v5p-2x2x4<br/>tpu-v5e-2x2<br/>tpu-v6e-2x2<br/>tpu-v6e-2x4"]
            System["<b>system</b><br/>GKE Node Pool (on-demand)<br/>n4-standard-4"]
          end

          subgraph Workloads["Workloads"]
            CustomMetrics["<b>Custom metrics adapter (HPA)</b>"]
            Jobset["<b>Jobset</b>"]
            Kueue["<b>Kueue</b>"]
            LWS["<b>LeaderWorkerSet (LWS)</b>"]
          end
        end
      end
    end

    subgraph Observability["Observability"]
      CloudLogging["<b>Cloud Logging</b><br/>Logging"]
      CloudMonitoring["<b>Cloud Monitoring</b><br/>Monitoring"]
      AutomaticMonitoring["<b>GKE automatic application monitoring</b><br/>Monitoring"]
      GMP["<b>Google Managed Service for Prometheus (GMP)</b>"]
    end

    subgraph Storage["Storage"]
      Buckets["<b>Buckets</b><br/>Cloud Storage"]
    end

    subgraph Artifacts["Artifacts"]
      ImageRepositories["<b>Image Repositories</b><br/>Artifact Registry"]
    end
  end
```

## Google Cloud: inference observability
https://storage.googleapis.com/gweb-cloudblog-publish/images/observability.max-1000x1000.png
_1298 chars, 15s_

# **Google Cloud Observability: Observability in Google Cloud & Beyond**

icon: blue bar chart icon

## **Cloud Monitoring**

Time series metrics for 60+ Google Cloud services and beyond, synthetic monitoring, SLO measurements, and easy dashboard creation

icon: green document icon

## **Cloud Logging**

Logs and events from Google Cloud sources and beyond, flexible routing, compliant storage, and exploratory tools for trends and insights

icon: yellow code brackets icon

## **Additional features**

Tracing for end-to-end visibility and flexible alerting

```mermaid
flowchart LR
    subgraph S1 [" "]
        A["60+ Cloud Services"]
        B["Metrics"]
        C["Logs"]
        D["Trace"]
        E["Audit Logs"]
        F["External Sources"]
        G["Managed Prometheus"]
    end
    A --> H["Highly performant, scalable storage"]
    B --> H
    C --> H
    D --> H
    E --> H
    F --> H
    G --> H
    H --> I["Observe trends, analyze, alert, & troubleshoot"]
    subgraph S2 [" "]
        I1["Laptop"]
        I2["Health check icon"]
        I3["Cloud console with logs"]
        I4["Exclamation mark"]
        I5["Stethoscope"]
    end
    I --> J1["Developer"]
    I --> J2["Platform Admins"]
    I --> J3["Business Analysts"]
    I --> J4["Security Analysts"]
```

Google Cloud

## Google Cloud: inference autoscaling
https://storage.googleapis.com/gweb-cloudblog-publish/images/autoscaling_28X3OCc.max-1000x1000.png
_267 chars, 22s_

# 4-Way Autoscaling

* More pods
* Horizontal Pod Autoscaler (HPA)
* Vertical Pod Autoscaler (VPA)
* Different pod size
* Workload
* Add more
* Make it bigger
* Cluster Autoscaler (CA)
* Infrastructure
* Node Auto-Provisioning (NAP)
* Different node size
* More nodes

## AWS: governed enterprise AI agent loop 1
https://d2908q01vomqb2.cloudfront.net/fc074d501302eb2b93e2554793fcaf50b3bf7291/2026/11/10/1711-1.png
_2321 chars, 54s_

```mermaid
graph TD
    UG["USER GOAL"]
    API["API GATEWAY / IDENTITY & POLICY<br/>Amazon API Gateway · Amazon Cognito · AWS IAM"]
    KNOW["KNOWLEDGE<br/>& STATE<br/><br/>Enterprise search<br/>Amazon Kendra / Q Business<br/><br/>Vector index<br/>OpenSearch Serverless<br/><br/>Short-term memory<br/>AgentCore Memory (short-term)<br/><br/>Long-term memory<br/>AgentCore Memory · DynamoDB"]
    PLATFORM["PLATFORM SERVICES<br/><br/>Model gateway<br/>Amazon Bedrock<br/><br/>Tool registry<br/>AgentCore Gateway<br/><br/>Secrets & IAM<br/>Secrets Manager · AgentCore Identity<br/><br/>Event bus<br/>Amazon EventBridge"]

    subgraph AR["AGENT RUNTIME<br/>Amazon Bedrock AgentCore Runtime"]
        UNDERSTAND["1<br/>UNDERSTAND<br/>Intent · Context · Constraints"]
        PLAN["2<br/>PLAN<br/>Decompose · Select tools · Success criteria"]
        RETRIEVE["3<br/>RETRIEVE<br/>Knowledge · Memory · Session state"]
        REASON["4<br/>REASON<br/>Model routing · Decide · Reflect"]
        ACT["5<br/>ACT & OBSERVE<br/>APIs · Code · Data · MCP tools<br/>AWS Lambda · Code Interpreter"]
        GATE["TOOL GATEWAY / POLICY ENFORCEMENT<br/>AgentCore Gateway"]
        APPROVAL["POLICY & APPROVAL GATE<br/>Bedrock Guardrails"]
        TRACE["STEP-LEVEL TRACING · LATENCY · TOKENS · TOOL STATUS<br/>CloudWatch · X-Ray"]
    end

    TRUST["TRUST & CONTROL<br/>Guardrails — Bedrock Guardrails<br/>Evaluations — Bedrock Evaluations<br/>Confidence — Automated reasoning checks<br/>Human approval — AWS Step Functions"]
    OUTCOME["VERIFIED OUTCOME<br/>Respond — Amazon Bedrock<br/>Write — Amazon S3 · DynamoDB<br/>Trigger workflow — AWS Step Functions<br/>ESCALATE / HITL — Amazon Connect · SNS"]
    GOVERNANCE["CROSS-CUTTING GOVERNANCE<br/>Security — AWS Security Hub<br/>Observability — Amazon CloudWatch<br/>Audit — AWS CloudTrail<br/>Cost — Cost Explorer<br/>Compliance — AWS Config"]

    UG --> API
    API --> UNDERSTAND
    KNOW <--> ACT
    UNDERSTAND --> PLAN
    PLAN -->|Bedrock models| RETRIEVE
    RETRIEVE --> REASON
    REASON --> ACT
    ACT --> UNDERSTAND
    PLAN <--> |Amazon Bedrock (FMs): Tool results · Errors · New evidence| ACT
    APPROVAL --> ACT
    REASON -->|Bedrock Guardrails| APPROVAL
    PLAN --> GATE
    GATE --> PLATFORM
    AR --> TRUST
    TRUST --> OUTCOME
    OUTCOME --> GOVERNANCE
```

## AWS: governed enterprise AI agent loop 2
https://d2908q01vomqb2.cloudfront.net/fc074d501302eb2b93e2554793fcaf50b3bf7291/2026/11/12/1711-2.png
_589 chars, 30s_

**THE FIVE-PHASE COGNITIVE LOOP**

```mermaid
graph TD
    understand["1<br/>UNDERSTAND<br/>Intent · Context<br/>Constraints"]
    plan["2<br/>PLAN<br/>Decompose · Select tools<br/>Success criteria"]
    retrieve["3<br/>RETRIEVE<br/>Knowledge · Memory<br/>Session state"]
    reason["4<br/>REASON<br/>Model routing<br/>Decide · Reflect"]
    observe["5<br/>ACT & OBSERVE<br/>APIs · Code · Data<br/>MCP tools"]
    understand --> plan
    plan --> retrieve
    retrieve --> reason
    reason --> observe
    observe --> understand
```

**ITERATIVE LOOP**  
Results feed back into Understand

## AWS: governed enterprise AI agent loop 3
https://d2908q01vomqb2.cloudfront.net/fc074d501302eb2b93e2554793fcaf50b3bf7291/2026/11/12/1711-3.png
_603 chars, 22s_

**TRUST & CONTROL: FOUR-GATE VERIFICATION PIPELINE**

```mermaid
graph LR
    A["Agent<br/>Output"] --> G1["Gate 1<br/>GUARDRAILS<br/>Content filtering<br/>PII detection<br/>Toxicity check"]
    G1 --> G2["Gate 2<br/>EVALUATIONS<br/>Factual accuracy<br/>Groundedness<br/>Hallucination detect"]
    G2 --> G3["Gate 3<br/>CONFIDENCE<br/>Self-assessed score<br/>Source attribution<br/>Threshold check"]
    G3 --> G4["Gate 4<br/>HUMAN (HITL)<br/>Approval workflow<br/>Risk-based routing<br/>Feedback capture"]
    G1 --> B["BLOCK"]
    G2 --> R["REVISE"]
    G3 --> E["ESCALATE"]
    G4 --> J["REJECT"]
```

## AWS: governed enterprise AI agent loop 4
https://d2908q01vomqb2.cloudfront.net/fc074d501302eb2b93e2554793fcaf50b3bf7291/2026/11/12/1711-4.png
_730 chars, 24s_

# FIVE PILLARS OF AGENT GOVERNANCE

| **SECURITY**        | **OBSERVABILITY**   | **AUDIT**         | **COST**         | **COMPLIANCE**        |
| ------------------- | ------------------- | ----------------- | ---------------- | --------------------- |
| Encryption          | Distributed tracing | Immutable logs    | Token metering   | Data residency        |
| VPC isolation       | Metrics dashboards  | Decision trails   | Model tiering    | Retention policies    |
| WAF + Shield        | Anomaly detection   | Tool call records | Budget alerts    | Data subject requests |
| Data classification | SLA monitoring      | Audit reports     | Cost attribution | Regulatory review     |


**CROSS-CUTTING GOVERNANCE FRAMEWORK**

## AWS: governed enterprise AI agent loop 5
https://d2908q01vomqb2.cloudfront.net/fc074d501302eb2b93e2554793fcaf50b3bf7291/2026/11/12/1711-5.png
_95 chars, 14s_

photo: Portrait of a smiling man with short brown hair wearing a blue and white checkered shirt

## AWS: RAG data ingestion pipeline 1
https://d2908q01vomqb2.cloudfront.net/f1f836cb4ea6efb2a0b1b99f41ad8b103eff4b59/2024/01/16/BDB-3880_1.png
_217 chars, 24s_

AWS Cloud 
Input dataset - OSCAR 
Question dataset - SQUAD 
Embedding model 
Parquet files 
Ray cluster Langchain 
Measure data ingestion time 
Measure query latency time 
Client side query using SQUAD data embeddings

## AWS: RAG data ingestion pipeline 2
https://d2908q01vomqb2.cloudfront.net/f1f836cb4ea6efb2a0b1b99f41ad8b103eff4b59/2024/01/16/BDB-3880_2.png
_1502 chars, 17s_

| Host / Cmd Line | State | ID    | IP / PID           | Actions | CPU Usage | Memory                   | GPU          | GRAM                  | Object Store Memory    | Disk(root)            | Sent     | Recei  |
| --------------- | ----- | ----- | ------------------ | ------- | --------- | ------------------------ | ------------ | --------------------- | ---------------------- | --------------------- | -------- | ------ |
| >               | ALIVE | db67a | 10.0.106.50 (Head) | Log     | 13.5%     | 128.21GB/186.62GB(68.7%) | \[0]: 100.0% | \[0]: 6869MB/15360MB  |                        | 947.54GB/194TB(47.7%) | 3.51MB/s | 111.31 |
| >               | ALIVE | 02512 | 10.0.126.189       | Log     | 11.8%     | 124.86GB/186.62GB(66.9%) | \[0]: 100.0% | \[0]: 10671MB/15360MB |                        | 957.76GB/194TB(48.2%) | 3.66MB/s | 28.32  |
| >               | ALIVE | 1057a | 10.0.115.86        | Log     | 12.3%     | 125.94GB/186.62GB(67.5%) | \[0]: 100.0% | \[0]: 6441MB/15360MB  | 47.18GB/55.24GB(85.4%) | 947.13GB/194TB(47.7%) | 3.21MB/s | 25.19  |
| >               | ALIVE | 2cb6e | 10.0.118.141       | Log     | 12.1%     | 123.07GB/186.62GB(65.9%) | \[0]: 100.0% | \[0]: 399MB/15360MB   | 42.47GB/55.24GB(74.9%) | 955.76GB/194TB(48.1%) | 3.60MB/s | 27.30  |
| >               | ALIVE | 5539a | 10.0.111.210       | Log     | 11.6%     | 116.44GB/186.62GB(62.4%) | \[0]: 100.0% | \[0]: 10321MB/15360MB | 48.86GB/55.24GB(88.4%) | 963.94GB/194TB(48.6%) | 3.45MB/s | 26.91  |

## Verdict (2026-12-08)

LlamaParse endpoints work live (10/10 returned, 14–54 s each). 7 of 10 gave structure; the
observability, GKE and RAG-pipeline diagrams came back as Mermaid with edges or nested groups
(41 `-->` edges in total). 2 were labels only (autoscaling, ingestion 1: a list of component
names with no links). 1 was an author photo that I selected by mistake; it was described as
a photo, which the pipeline stores as a machine-generated description and not as a diagram.
Decision: accept LlamaParse as the diagram describer. A vision-model fallback is not needed for now.
