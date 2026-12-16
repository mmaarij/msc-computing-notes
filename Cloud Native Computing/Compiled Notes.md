# Week 1: Introduction to Cloud Computing and Abstractions

## Historical Evolution of Modern Computing

Modern computing evolved across five major eras, defined by **how computing resources are organised and accessed** and **how computing functionality is delivered to users**:

| Era | Timeframe | Core Architectural Paradigm | Key Characteristics & Limitations |
| :--- | :--- | :--- | :--- |
| **Mainframe Era** | 1960s--1970s | Centralised time-sharing machines (e.g., IBM System/360) | Big, expensive shared machines serving 1,000s of users via dumb terminals over primitive networks; batch job processing from tape/cards; compute was scarce and precious |
| **Personal Computing Revolution** | 1980s--1990s | Standalone home/desktop PCs | Affordable local hardware, shrink-wrapped software, local storage; fragmented landscape with incompatible hardware, painful software version management, and poor data portability |
| **Client-Server Model** | 1990s--2000s | Distributed request-response separation of concerns | Enterprise application servers handle business logic and shared data; desktop **"fat clients"** handle UI and local processing; network becomes critical infrastructure |
| **Web Applications & Virtualisation** | 2000s--2010s | Dynamic web apps + hypervisor virtual servers | Browser acts as universal **"thin client"** (AJAX, JavaScript, Rails/Django/Spring, APIs, SOA) with no client install and centralised updates; virtualisation runs multiple virtual OS instances on one physical server |
| **Cloud-Native Era** | 2010s--Present | Elastic, automated, distributed cloud systems | Return to centralised resource pools with modern self-service, containers, orchestration, microservices, and serverless platforms |

### Physical Servers vs Virtual Servers

```
BEFORE: Physical Servers (1 App / Server)     AFTER: Virtual Servers (Hypervisor)
+-------------------+  +-------------------+  +-----------------------------------+
|       App 1       |  |       App 2       |  |    [ App 1 ]       [ App 2 ]      |
|  Operating System |  |  Operating System |  |   [Virtual OS]    [Virtual OS]    |
|  Physical Server  |  |  Physical Server  |  +-----------------------------------+
+-------------------+  +-------------------+  |       Hypervisor (e.g. VMware)    |
Problems:                                     +-----------------------------------+
- Wasted CPU/RAM capacity                     |     One Powerful Physical Server  |
- Expensive dedicated hardware                |       (CPU, RAM, Storage)         |
- Hard to manage and scale                    +-----------------------------------+
                                              Benefits: Higher efficiency, lower
                                              cost, easier management
```

### Emergence of Cloud Computing (Mid-2000s)

- In **2006**, **Amazon Web Services (AWS)** launched on-demand network access to a shared pool of foundational computing resources:
  - **Compute:** Elastic Compute Cloud (**EC2**)
  - **Storage:** Simple Storage Service (**S3**)
  - **Messaging:** Simple Queue Service (**SQS**)

* * *

## Cloud Computing Fundamentals (NIST SP 800-145)

### NIST Definition of Cloud Computing

> *"Cloud computing is a model for enabling ubiquitous, convenient, on-demand network access to a shared pool of configurable computing resources (e.g., networks, servers, storage, applications, and services) that can be rapidly provisioned and released with minimal management effort or service provider interaction."* — **NIST Special Publication 800-145 (2011)**

### Return of Old Ideas vs Truly New Ideas

- **Return of Old Mainframe Ideas:**
  - Network access to remote computing resources
  - Shared underlying infrastructure pools
  - **Multi-tenancy** (multiple organisations sharing physical hardware)
- **New Cloud-Era Ideas:**
  - **On-demand self-service provisioning** (automated APIs, no human tickets)
  - **CapEx to OpEx shift:** Replacing heavy upfront Capital Expenditure (buying servers) with variable Operational Expenditure (pay-as-you-go consumption)
  - **Elasticity:**

> *"Elasticity is the degree to which a system is able to adapt to workload changes by provisioning and de-provisioning resources in an automatic manner, such that at each point in time the available resources match the current demand as closely as possible."* — **N. R. Herbst (ICAC 2013)**

### Five Essential Characteristics of Cloud Computing

1. **On-Demand Self-Service:** Users provision computing capabilities automatically without requiring human intervention from the service provider.
2. **Broad Network Access:** Capabilities are available over the network and accessed through standard mechanisms across heterogeneous devices (phones, laptops, workstations).
3. **Resource Pooling:** Providers pool physical and virtual resources using **multi-tenant** models to serve multiple consumers dynamically based on demand.
4. **Rapid Elasticity:** Capabilities can be elastically provisioned and released—often automatically—to scale rapidly outward and inward commensurate with demand.
5. **Measured Service:** Cloud systems automatically control, monitor, and bill resource usage according to actual consumption (metering).

### Layers of "The Cloud"

- **Cloud Infrastructures:** Underlying physical IT data-centre infrastructure supporting cloud computing.
- **Cloud Computing:** On-demand network access to shared, configurable computing resources.
- **Cloud Services:** Consumable service abstractions (**IaaS, CaaS, PaaS, FaaS, SaaS**) offered by major Cloud Service Providers (**AWS**, **Google Cloud Platform**, **Microsoft Azure**).

* * *

## Cloud Deployment Models

| Deployment Model | Ownership & Hosting | Key Characteristics & Trade-Offs |
| :--- | :--- | :--- |
| **Public Cloud** | Owned and operated by third-party cloud providers (AWS, GCP, Azure) | Resources shared across multiple organisations; lowest upfront cost, maximum elasticity |
| **Private Cloud** | Used exclusively by a single organisation (on-premises or dedicated third-party) | Greater control, customisation, and regulatory isolation at higher capital/operational cost |
| **Hybrid Cloud** | Combination of public and private clouds linked to share data and applications | Provides deployment flexibility and optimises existing on-premises investments |
| **Multi-Cloud** | Uses multiple distinct public cloud providers for different services | Avoids single-vendor lock-in, uses best-of-breed services, and increases resilience |

* * *

## Cloud Service Models and the Power of Abstraction

### What Is an Abstraction?

- An **abstraction** hides complex implementation details of an underlying system, exposes only the essential features and interfaces users need, and provides a simplified model for working at a higher conceptual level.
- **Familiar Abstractions in Computing:**
  - **Programming Languages:** Abstract away raw machine code and manual memory management.
  - **Operating Systems:** Abstract physical hardware details from user applications.
  - **APIs:** Abstract internal service mechanics behind clean function or HTTP calls.
  - **DBMS:** Abstract low-level disk files and B-tree indexes behind declarative SQL queries.

### Five Cloud Service Models (Spectrum of Abstraction)

Different cloud service models shift increasing amounts of operational management from the **Consumer** to the **Cloud Platform**:

| Service Model | Platform Category | What the **Platform** Provides | What the **Consumer** Manages |
| :--- | :--- | :--- | :--- |
| **IaaS** | Infrastructure Platform | Raw compute, storage, and networking resources (e.g., AWS EC2) | Provisions, configures, and manages OS, servers, network, and storage |
| **CaaS** | Container Platform | Container engine, orchestrator, and underlying infrastructure (e.g., EKS, GKE, ECS) | Builds, deploys, and manages containerised workloads and clusters |
| **PaaS** | Application Platform | Development/deployment tools, managed runtimes, APIs, and underlying infrastructure | Builds, deploys, and manages application code and data |
| **FaaS** | Serverless Platform | Execution runtime, entire underlying infrastructure, and automatic scaling (e.g., AWS Lambda) | Builds and deploys individual stateless functions |
| **SaaS** | Software Platform | Both the finished software application and the entire infrastructure needed to run it | Simply consumes the service over a network |

### Three Categories of Cloud Abstractions

- **Infrastructure Abstractions:** Virtual Machines, Container platforms, Serverless platforms.
- **Service Abstractions:** Database as a Service (DBaaS), Message queues, Load balancers.
- **Platform Abstractions:** Kubernetes, CI/CD platforms, Infrastructure as Code (IaC).

* * *

# Week 2: Cloud-Native Mindset, Reliability, and Modern Application Requirements

## Designing for Failure: The September 2015 AWS Outage

### What Happened on 20 September 2015

- A **DynamoDB** metadata update in the **AWS `us-east-1` (N. Virginia)** region triggered a cascading failure:
  - **10 AWS services** went completely down and **24 services** were affected.
  - Major internet platforms—including **Netflix, Reddit, Airbnb, Tinder, Medium, and IMDb**—experienced disruption.
- **Why Netflix Weathered the Storm:**
  - Despite running entirely on AWS, Netflix recovered rapidly because it engineers its cloud systems under the assumption that **infrastructure will fail**.
  - Cloud-native resilience is not achieved by buying infallible hardware—it is achieved by building **fault-tolerant, distributed software**.

* * *

## Anatomy of a Cloud Data Centre and Hardware Failure Rates

### Data Centre Machinery Hierarchy (Google / Jeff Dean)

Modern hyperscale cloud providers build clusters from thousands of commodity machines arranged in a three-tier physical hierarchy:

```
Individual Server        Local Rack (40-80 Servers)      Cluster (30+ Racks)
+-----------------+      +------------------------+      +-----------------------+
| CPUs + L1/L2 $  | ---> | 40-80 Commodity Nodes  | ---> | 30+ Racks linked by   |
| DRAM & Disks    |      | + Top-of-Rack Switch   |      | Cluster Switch        |
+-----------------+      +------------------------+      +-----------------------+
```

| Scale Level | Aggregate DRAM Capacity & Access | Aggregate Disk Capacity & Access |
| :--- | :--- | :--- |
| **One Server** | $16\text{ GB}$, latency $100\text{ ns}$, bandwidth $20\text{ GB/s}$ | $2\text{ TB}$, latency $10\text{ ms}$, bandwidth $200\text{ MB/s}$ |
| **Local Rack (80 Servers)** | $1\text{ TB}$, latency $300\ \mu\text{s}$, bandwidth $100\text{ MB/s}$ | $160\text{ TB}$, latency $11\text{ ms}$, bandwidth $100\text{ MB/s}$ |
| **Cluster (30+ Racks)** | $30\text{ TB}$, latency $500\ \mu\text{s}$, bandwidth $10\text{ MB/s}$ | $4.80\text{ PB}$, latency $12\text{ ms}$, bandwidth $10\text{ MB/s}$ |

### Failure at Scale Is Normal, Not Exceptional

- **The 10,000-Server Thought Experiment:** Even if you start with ultra-reliable servers boasting a Mean Time Between Failures (**MTBF**) of **30 years** ($\approx 10{,}950\text{ days}$), building a system with **10,000 servers** guarantees you will watch roughly **one server fail every single day**!
- **Typical Yearly Hardware Flakiness Metrics:**
  - **$1\text{--}5\%$** of disk drives die every year.
  - Servers crash at least twice per year (**$2\text{--}4\%$** annual failure rate).
  - Networking hardware (switches, NICs, links) will also fail.
- **Architectural Implication:** Reliability must be engineered in **software and deployment topology**, not assumed from hardware.

* * *

## Cloud Redundancy Abstractions: Regions and Availability Zones

AWS partitions its global infrastructure into two nested fault-isolation layers:

- **Regions:** Distinct geographic areas (e.g., `us-east-1` N. Virginia, `us-west-1` N. California, `us-west-2` Oregon), completely independent of one another.
- **Availability Zones (AZs):** Multiple isolated data-centre locations within a single region (e.g., `us-east-1a`, `us-east-1b`, `us-east-1c`, `us-east-1d`) with independent power, cooling, and networking.

### Comparing Three Deployment Resiliency Profiles

| Deployment Pattern | Illustrative Example | Fault Tolerance Achieved | Impact if `us-east-1` Fails |
| :--- | :--- | :--- | :--- |
| **Single-AZ, Single-Region** | **IMDb** (`us-east-1b` only) | None — single point of failure | Total outage |
| **Multi-AZ, Single-Region** | **Nest** (`us-east-1b` + `us-east-1c`) | Survives a single AZ/data-centre outage | Total outage if the entire region fails |
| **Multi-AZ, Multi-Region** | **Netflix** (`us-east-1` + `us-west-1` + `us-west-2`) | Survives both AZ failures and complete regional outages | Continues serving users from surviving regions |

* * *

## Five Modern Application Requirements Driving Cloud-Native Architecture

Traditional monolithic architectures cannot satisfy modern user and business expectations across five dimensions:

1. **Zero Downtime:**
   - Users expect $24/7$ continuous availability with no planned maintenance windows.
   - Frequent, automated releases (sometimes multiple releases per day) eliminate risky "big-bang" downtime deployments.

2. **Shortened Feedback Cycles:**
   - Releasing small incremental changes rapidly reduces risk through immediate user and operational feedback.
   - Monolithic codebases are too tightly coupled and slow to build, test, and ship safely; cloud-native architectures decouple services to accelerate delivery.

3. **Mobile and Multi-Device Support:**
   - **Milestone (April 2015):** Global mobile internet usage surpassed desktop usage for the first time.
   - Users expect seamless state transitions across iOS, Android, and desktop web, generating bursty traffic patterns (such as frequent mobile app refreshes) that demand dynamically scalable backend APIs.

4. **Connected Devices (Internet of Things — IoT):**
   - Billions of connected sensors and consumer devices (home automation alone estimated at **\$53B** by 2022) generate massive continuous data volumes, driving the need for **edge computing** and highly distributed infrastructure.

5. **Data-Driven Applications:**
   - Large, centralised monolithic databases struggle with high write volumes, geographically distributed data sources, and independent microservice release cycles.
   - **Cloud-Native Solution:** A network of smaller, localised, purpose-built databases powering applications that continuously learn and adapt using live data.

### What the Cloud-Native Mindset Enables

- Fast, safe deployments and continuous delivery
- Elastic scalability to billions of users and IoT devices
- Resilience through redundancy and fault-tolerant distributed design
- Organisational agility to adapt to shifting user demands and technologies

* * *

# Week 3: Cloud-Native Configuration Management and Spring Cloud Config

## What Configuration Is and Why Traditional Approaches Fail

- **Core Definition:** **Configuration** is everything that varies between deployments of the exact same code (dev, test, staging, production):
  - Database connection strings and credentials
  - API endpoints and external service URLs
  - Feature flags and runtime toggles
  - Resource limits (memory caps, timeouts, thread-pool sizes)
  - Logging levels and output destinations
- **Key Principle:** *"Code is the **what**; configuration is the **where** and **how**."*

### Traditional Monolithic Configuration and Its Six Failure Modes

In traditional monolithic applications (such as Java `WAR`/`EAR`/`JAR` archives), configuration files (`application.properties`, `log4j.properties`, `web.xml`) were bundled directly inside the build artefact at compile time.

- **Six Problems with Bundled Configuration:**
  1. **Tight coupling:** Configuration is baked inside application code.
  2. **Rebuild required:** Changing a single URL or timeout forces a full rebuild and new build artefact.
  3. **Environment proliferation:** Teams end up building separate artefacts (`app-dev.war`, `app-prod.war`) instead of promoting one verified binary.
  4. **No runtime flexibility:** Settings cannot change without redeploying the entire application.
  5. **Security risks:** Database passwords and API keys get committed into version control.
  6. **Audit trail gaps:** Hard to track who changed which setting in which environment.

* * *

## The Fifteen-Factor App Methodology and Factor III (Config)

Originating from Heroku's **Twelve-Factor App** (2011) and extended to **Fifteen Factors** for modern cloud-native systems:

| Factor | Name | Factor | Name | Factor | Name |
| :---: | :--- | :---: | :--- | :---: | :--- |
| **1** | Codebase | **6** | Processes | **11** | Logs |
| **2** | Dependencies | **7** | Port binding | **12** | Admin processes |
| **3** | **Config** | **8** | Concurrency | **13** | **API First** *(new)* |
| **4** | Backing services | **9** | Disposability | **14** | **Telemetry** *(new)* |
| **5** | Build, release, run | **10** | Dev/prod parity | **15** | **Authentication & Authorization** *(new)* |

### Factor III: Store Config in the Environment

- **The Open-Source Litmus Test:** *"A litmus test for whether an app has all config correctly factored out of the code is whether the codebase could be made **open source at any moment**, without compromising any credentials."*
- **Build + Config = Release:** One immutable **build** artefact is combined with environment-specific **configuration** to produce each environment's **release**.

| Belongs in **Code** | Belongs in **Configuration** |
| :--- | :--- |
| Business logic and algorithms | Resource locations (URLs, hostnames, file paths) |
| Data structures and domain models | Credentials, tokens, and secrets |
| Internal constants | Environment-specific values (dev vs prod) |
| Sensible fallback defaults | Operational parameters (timeouts, pool sizes, feature flags) |

* * *

## Configuration Management Patterns and Centralised Architecture

### Configuration Priority Hierarchy and Strategies

Configuration sources follow a clear **precedence hierarchy (highest to lowest)** where higher layers override lower layers:

1. **Runtime overrides** (command-line arguments)
2. **Environment variables** (OS / container / pod level)
3. **External configuration service** (centralised config server)
4. **Configuration files** (mounted volumes / external files)
5. **Default values** (built into code as safe fallbacks)

- **Six Common Configuration Strategies (Often Combined):**
  1. **Configuration Files:** YAML, JSON, `.properties` files
  2. **Environment Variables:** OS-level or container-level key-value pairs
  3. **Configuration Server:** Centralised HTTP/REST service backed by Git
  4. **Service Registry:** Configuration paired with service discovery
  5. **Secret Managers:** Dedicated credential stores (HashiCorp Vault, AWS Secrets Manager)
  6. **Feature Flag Services:** Dynamic runtime toggling of features

### Centralised Configuration Architecture

```
   +-----------------------+
   | Version Control (Git) | <--- Administrators commit & PR config changes
   +-----------+-----------+
               | Configuration Files
               v
   +-----------------------+
   |  Configuration Server | (REST API, encryption, versioning, audit)
   +-----------+-----------+
               | HTTP / REST API
    +----------+----------+----------+
    v          v          v          v
 [App 1]    [App 2]    [App 3]    [App 4]
 (Fetch at startup and/or refresh dynamically)
```

- **Why Centralise?** Enables consistency at scale across dozens/hundreds of services, full Git auditability (history, rollback, branching, pull-request reviews), centralised secrets encryption, and updates without rebuilding services.
- **Separation of Concerns (5 Layers of Config):** (1) Application defaults $\to$ (2) Common cross-environment config $\to$ (3) Environment overrides $\to$ (4) Service-specific settings $\to$ (5) Per-instance overrides (rare).

* * *

## Configuration in Spring Boot: Properties, Profiles, and Externalisation

### Spring `Environment` Abstraction and Property Precedence

Spring Boot's `Environment` abstraction unifies all configuration sources under a strict **order of precedence (highest to lowest)**:

1. `@TestPropertySource` annotations on test classes
2. Command-line arguments (`--atu.greeting="..."`)
3. JVM System properties (`System.getProperties()`, e.g., `-Datu.greeting="..."`)
4. OS environment variables (`System.getenv()`, e.g., `ATU_GREETING="..."`)
5. Configuration data files (`application.yml` / `application.properties`), further ordered:
   1. Profile-specific files **outside** the JAR
   2. Default `application.yml` **outside** the JAR
   3. Profile-specific files **inside** the JAR
   4. Default `application.yml` **inside** the JAR
6. `@PropertySource` annotations on `@Configuration` classes
7. Default properties from `SpringApplication.getDefaultProperties()`

- **Relaxed Binding:** Spring Boot automatically maps uppercase Linux environment variable naming (`ATU_GREETING`) to dot-separated property keys (`atu.greeting`).
- **Placeholder Substitution Syntax:** `${DB_USER:postgres}` reads `DB_USER` from the environment and falls back to `postgres` if unset.

### Three Ways to Access Properties in Spring Boot

1. **`Environment` Object:** Inject `Environment` and call `environment.getProperty("server.port")`.
2. **`@Value` Injection:** Inject individual values via `@Value("${server.port}")`.
3. **Type-Safe `@ConfigurationProperties` Bean (Best Practice):**

```java
@SpringBootApplication
@ConfigurationPropertiesScan
public class CatalogServiceApplication {
    public static void main(String[] args) {
        SpringApplication.run(CatalogServiceApplication.class, args);
    }
}

@ConfigurationProperties(prefix = "atu")
public class AtuProperties {
    private String greeting;
    public String getGreeting() { return greeting; }
    public void setGreeting(String greeting) { this.greeting = greeting; }
}
```

- **Why Keep Default Property Files Inside the Codebase?** They establish **sensible defaults** and serve as an **executable specification** documenting every configuration property the application supports.

### Spring Profiles vs Environment Variables

- **Profiles** define logical groups of Spring beans (`@Profile("testdata")`) and property overrides (`application-dev.yml`, `application-prod.yml`) loaded only when that profile is active (`--spring.profiles.active=prod` or `SPRING_PROFILES_ACTIVE=prod`). Multiple profiles can be active simultaneously; profile-specific properties override base `application.yml`.
- **Best Practice — Use Both Together:** Use **Profiles** for structured, nested application-level configurations, and **Environment Variables** for secrets, infrastructure endpoints, and runtime overrides across VMs, containers, and Kubernetes.

* * *

## Dynamic Configuration and Distributed Consistency Challenges

### Runtime Refresh Mechanisms

- **Scenarios Requiring Dynamic Updates Without Restart:** Feature flag toggling, circuit breaker threshold tuning, rate-limiting adjustments, logging-level changes, A/B testing parameters, and emergency operational controls.
- **Five Refresh Approaches:** (1) Polling, (2) Push notifications, (3) Event bus broadcasts (e.g., Spring Cloud Bus), (4) File-system/API watch mechanisms, and (5) Manual operator-initiated trigger.
- **Safe Runtime Handling:** Clearly distinguish **refreshable** vs **immutable** configuration—changing connection pools may require connection draining, circuit breakers must preserve state cleanly, and stale cached values must be invalidated.

### Distributed Configuration Challenges and High Availability

- **Consistency Hazards:** During rollout or network partitions, different service instances can briefly run different config versions (configuration drift) or fail to refresh.
  - *Mitigations:* Version configuration explicitly, verify config in health checks, roll out gradually, and monitor for drift.
- **The Bootstrap Problem & High Availability:** Because every service depends on the Config Server at startup, a non-HA Config Server becomes a **Single Point of Failure (SPOF)**.
  - *HA Strategies:* Run multiple Config Server replicas behind a load balancer, enable client-side caching, configure fallback local defaults (`optional:configserver:...`), and optionally locate the config server via a Service Registry.

* * *

## Spring Cloud Config Implementation

### Server, Git Repository, and Client Setup

- **Config Server (`@EnableConfigServer`):** A Spring Boot app on port `8888` with `spring-cloud-config-server` pointing to a Git repo (`spring.cloud.config.server.git.uri`, `default-label: main`, `search-paths: ['{application}']`).
- **Git Repo Naming Convention:** `{application}-{profile}.yml` (e.g., `application.yml`, `catalog-service.yml`, `catalog-service-prod.yml`).
- **REST API Endpoints:** `/{application}/{profile}[/{label}]` (e.g., `GET /catalog-service/prod`) returns merged JSON/YAML `propertySources` along with the Git commit `version`.
- **Config Client Setup (`spring-cloud-starter-config`):**

```yaml
spring:
  application:
    name: catalog-service
  config:
    import: "optional:configserver:http://localhost:8888"
```

- **8-Step Startup Resolution Order:** Client contacts Config Server $\to$ requests `{app}` + `{profile}` $\to$ server reads Git $\to$ server merges base + profile $\to$ returns merged config $\to$ client merges with local config $\to$ client merges with environment variables $\to$ app boots.
- **Dynamic Refresh with Actuator:** Add `spring-boot-starter-actuator`, annotate reloadable beans with **`@RefreshScope`**, and trigger refresh via `curl -X POST http://localhost:8080/actuator/refresh`.
- **Alternative Config Server Backends:** Git, SVN, Native (local filesystem for dev), **HashiCorp Vault** (secrets), JDBC, AWS Parameter Store, and Azure Key Vault (multiple backends can run simultaneously).

### Six-Level Configuration Maturity Journey

1. Hard-coded values in source code
2. Properties files bundled inside deployment artefacts
3. Environment variables
4. External configuration files
5. Centralised configuration server (versioned in Git)
6. Dynamic runtime refresh capability

* * *

# Week 4: Virtualisation, Linux Kernel Primitives, and Container Fundamentals

## Processes and the Need for Stronger Isolation

- **Process Basics:** A process is a running program instance with its own memory space and execution context, scheduled by the OS kernel and requesting finite CPU, memory, and I/O resources via system calls.
- **Limitations of Traditional OS Process Isolation:**
  - All processes share one OS kernel (single point of failure).
  - Processes share a single global view of hostnames, network interfaces, and filesystems.
  - Resource limits are primarily system-wide rather than tightly enforced per workload.
  - Cannot run conflicting OS versions or incompatible library stacks side by side.
- **Four Drivers for Isolation:** **Stability** (contain crashes), **Resource Guarantees** (prevent noisy-neighbour starvation), **Multi-Tenancy** (share infrastructure safely across customers), and **Security** (restrict blast radius of compromised processes).

* * *

## History of Virtualisation: From Mainframes to Containers

Virtualisation inserts an abstraction layer between physical hardware and workloads responsible for **resource allocation**, **isolation**, **multiplexing**, and **translation**.

### Hardware Virtualisation (VMs) vs OS-Level Virtualisation (Containers)

| Dimension | **Hardware Virtualisation (VMs)** | **OS-Level Virtualisation (Containers)** |
| :--- | :--- | :--- |
| **Mechanism** | Hypervisor (**Type 1 Bare-Metal**: ESXi, Xen, KVM; **Type 2 Hosted**: VirtualBox, VMware Workstation) mediates physical hardware | Host OS kernel creates isolated user-space environments sharing **one shared host kernel** |
| **OS Overhead** | Heavy — every VM boots a complete separate **Guest OS** and kernel | Lightweight — no guest OS kernel; shares host kernel |
| **Startup Time** | Seconds to minutes | **Milliseconds** |
| **Isolation Boundary** | Stronger hardware-assisted isolation | Kernel-enforced process isolation (namespaces + cgroups) |
| **Examples** | VMware, KVM (2007), Xen (2003), Hyper-V, AWS EC2 (2006) | Docker, LXC, FreeBSD Jails |

### Key Historical Milestones Leading to Modern Containers

1. **IBM CP/CMS (1960s--1970s):** Ran on IBM System/360 Model 30. The **Control Program (CP)** hypervisor multiplexed hardware so each user ran their own isolated OS (**CMS**) — proving hardware virtualisation and multi-tenant isolation.
2. **Unix `chroot` (1979):** Added in Unix Version 7; changed a process's root directory (`/`) to a subdirectory (e.g., `chroot /var/chroot /bin/bash`). First mainstream OS-level filesystem isolation, **but** lacked process/network/user isolation and could be escaped by privileged processes.
3. **FreeBSD Jails (2000):** Driven by ISP multi-tenant hosting; extended `chroot` with robust **filesystem, process, network (own IP), user (restricted root), and hostname isolation** while sharing one kernel.
4. **Linux Namespaces (2002--2020):** Kernel feature isolating *what a process can see*:
   - **`PID`:** Process ID tree (container cannot see host processes)
   - **`NET`:** Network interfaces, IP addresses, routing tables, firewall rules
   - **`MNT`:** Mount points and root filesystem view
   - **`UTS`:** Hostname and domain name
   - **`IPC`:** Inter-process communication primitives
   - **`USER`:** User and group ID mappings
   - **`Cgroup`:** Control group hierarchy visibility
   - **`Time`:** Independent system clocks
5. **Linux Control Groups (`cgroups`):** Kernel feature enforcing *how much resource a process can consume* (accounting and limits for **CPU**, **Memory & OOM behaviour**, **Block I/O**, **Network bandwidth via `tc`**, and **Device access**).
6. **LXC — Linux Containers (2008):** First userspace tool combining **namespaces + cgroups + rootfs + networking + security policies** into coherent **system containers** (lightweight long-lived VMs, contrasting with Docker's ephemeral **application containers**).

* * *

## Docker, OCI Standards, Architecture, and Layered Images

### Docker (2013) and the Open Container Initiative (OCI, 2015)

- **Why Docker Sparked the Cloud-Native Revolution:** Wrapped existing Linux kernel primitives (namespaces and cgroups) in a developer-friendly CLI, a **layered image format**, a declarative **`Dockerfile`** build system, and a public registry (**Docker Hub**) — realising *"Build once, run anywhere"*.
- **Open Container Initiative (OCI, 2015):** Vendor-neutral standards preventing container lock-in across three specs:
  - **Image Spec:** How container images are structured and packaged.
  - **Runtime Spec:** How containers are created and executed.
  - **Distribution Spec:** How images are pushed to and pulled from registries.
- **Image vs Container:**
  - **Image:** Immutable, read-only template/snapshot containing application code, runtime, libraries, and dependencies.
  - **Container:** A live, isolated **running instance** of an image with a thin writable layer mounted on top.

### Docker Client-Server Architecture and Execution Chain

```
Docker CLI  --->  dockerd  --->  containerd  --->  runc  --->  Container Process
  (User)       (REST API,       (Lifecycle &      (OCI Low-    (Isolated Linux
                Images,          Image Pulls,      Level        Namespaces &
                Nets/Vols)       Supervises runc)  Runtime)     cgroups)
```

- **`dockerd` (Docker Daemon):** REST API server handling CLI commands, image builds/pushes, networks, volumes, and Docker Compose/Swarm; delegates container execution to `containerd`.
- **`containerd`:** Industry-standard container lifecycle manager (start, stop, pause, pull/extract layers, supervise `runc`); used directly by both Docker and Kubernetes.
- **`runc`:** Lightweight Go reference implementation of the **OCI Runtime Spec** that actually configures Linux namespaces and cgroups and spawns the container process.

### Layered Filesystem Architecture and Build Cache Optimisation

Every `Dockerfile` instruction adds a cached, **read-only layer** stacked on top of the previous layer; launching a container adds one thin **writable container layer** on top.

```
+----------------------------------------------+
|  Writable Container Layer (ephemeral)        | <-- Created at docker run
+----------------------------------------------+
|  Layer 6: EXPOSE 3000 / CMD (metadata only)  |
+----------------------------------------------+
|  Layer 5: COPY . .  (Application Code)       | <-- Changes most frequently
+----------------------------------------------+
|  Layer 4: RUN npm install (~50 MB)           | <-- Cached unless package.json changes!
+----------------------------------------------+
|  Layer 3: COPY package*.json ./ (few KB)     |
+----------------------------------------------+
|  Layer 2: WORKDIR /app                       |
+----------------------------------------------+
|  Layer 1: FROM node:18-alpine (~40 MB base)  |
+----------------------------------------------+
```

- **Critical Layer-Ordering Rule:** Place instructions that change **least frequently** (base image, dependency manifests, `npm install`) *before* instructions that change **most frequently** (`COPY . .`).
  - *Bad Order:* `COPY . .` before `RUN npm install` invalidates the dependency cache on **every single source code edit**.
  - *Good Order:* `COPY package*.json ./` $\to$ `RUN npm install` $\to$ `COPY . .` reuses the cached dependency layer whenever only application source files change.

* * *

# Week 5: Container Networking and Persistent Storage with Docker

## Container Networking and Network Namespaces

- **Default Isolation:** Every container runs inside its own Linux **network namespace** with its own virtual interface (`eth0`), IP address (e.g., `172.17.0.7/16`), routing table, and ports.
- **Four Benefits of Network Namespaces:** **Isolation** (no interference), **Security** (compromised container cannot sniff another's traffic), **Flexibility** (multiple containers can all listen on port `80` internally without colliding), and **Portability**.

### Docker Network Drivers Overview

| Driver | Scope | Use Case & Trade-Offs |
| :--- | :--- | :--- |
| **`bridge`** | Single host | **Default driver;** software switch connecting containers on the same host |
| **`host`** | Single host | Removes network isolation; container shares host's network stack directly (best latency/throughput, no port mapping, but port conflicts and weaker security — suited to monitoring/performance-critical tools) |
| **`none`** | Single host | Completely disables networking (loopback only) — suited to isolated batch jobs, secure builds, or offline testing |
| **`overlay`** | Multi-host | Distributed virtual network spanning multiple hosts (Docker Swarm / cluster networking) |
| **`macvlan`** | Single host | Assigns a real MAC address so container appears as a physical network device |
| **`container:<name>`** | Single host | Shares another container's exact network namespace (communicate via `localhost`) — basis of the **Kubernetes Pod** networking pattern |

* * *

## Bridge Networks, Masquerading, Custom Networks, and Port Publishing

### Default Bridge and Masquerading (NAT)

- When Docker Engine starts, it creates the default `bridge` network (`172.17.x.x`).
- **Masquerading:** Because container IPs (`172.17.0.2`) are private and non-routable on the internet, the Docker host acts as a NAT gateway, **masking outbound container packets** so external servers see the routable host IP (`192.168.1.100`) and return responses cleanly back through the host bridge.

```
Container (172.17.0.2) ---> Docker Bridge ---> Host NAT (192.168.1.100) ---> Internet
                                                  ^
                                        Masquerading happens here
```

### Default Bridge Limitations vs User-Defined Bridge Networks

- **Five Problems with the Default Bridge:** (1) No automatic DNS resolution between containers, (2) must hardcode IP addresses, (3) IPs change on restart, (4) all unrelated containers share one flat network, and (5) higher risk of conflicts.
- **User-Defined Bridge Networks Solve All Five:**
  - **Built-in Automatic DNS Service Discovery:** Containers reach peers directly by container name (`ping db`, `curl http://api:3000`) or custom **`--network-alias`** aliases (`--network-alias database`).
  - **Dynamic Attachment:** Connect/disconnect running containers on the fly (`docker network connect` / `disconnect`).

```bash
docker network create my-app-net
docker run -d --name db --network my-app-net --network-alias database postgres
docker run -d --name app --network my-app-net myapp:latest
```

### Port Publishing (`-p` / `-P`)

- **Format:** `[HOST_IP:]HOST_PORT:CONTAINER_PORT[/PROTOCOL]`
  - `docker run -d -P nginx` — publishes exposed ports to random host ports.
  - `docker run -d -p 8080:80 nginx` — maps host port `8080` to container port `80`.
  - `docker run -d -p 127.0.0.1:8080:80 nginx` — restricts exposure strictly to localhost.

### Multi-Network Security Isolation (Defence in Depth)

Create explicit network boundaries so each tier only joins the networks it genuinely needs (Principle of Least Privilege):

```
Internet ---> [ web:80 ] ---> frontend net ---> [ api ] ---> backend net ---> [ db ]
```

- `web` joins `frontend` only; `api` joins both `frontend` and `backend`; `db` joins `backend` only.
- **Security Outcome:** `web` can reach `api`, and `api` can reach `db`, **but `web` cannot reach `db` directly** and the Internet cannot reach `api` or `db`.

* * *

## Persistent Storage: Volumes, Bind Mounts, and `tmpfs`

Because a container's writable layer is **ephemeral** (destroyed when the container is removed), Docker provides three persistent/external storage mechanisms:

| Storage Mechanism | Managed By | Persistence & Best Use Cases | Example Command |
| :--- | :--- | :--- | :--- |
| **Named Volumes** | Docker (stored in Docker's managed directory) | Persists beyond container removal; easily shared across multiple containers and backed up via Docker CLI — **recommended for production databases & uploads** | `docker run -v postgres-data:/var/lib/postgresql/data postgres:15` |
| **Anonymous Volumes** | Docker (random ID assigned) | Created without a name; persists across restarts, usually removed on container deletion; useful for temporary caches/logs and Docker Desktop performance | `docker run -d -v /app/cache nginx` |
| **Host Bind Mounts** | Host OS filesystem | Maps an existing host directory bidirectionally into container; tight host coupling and security considerations — **ideal for local development live-reload** | `docker run --mount type=bind,src=/host/path,dst=/container/path nginx` |
| **`tmpfs` Mounts** | Host RAM (in-memory) | Stored strictly in host memory (never written to disk); ideal for temporary secrets or high-speed scratch state | `--mount type=tmpfs,dst=/app/tmp` |

- **Essential Volume CLI Commands:** `docker volume create`, `docker volume ls`, `docker volume inspect`, `docker volume rm`, and `docker volume prune` (removes unused volumes).

* * *

# Week 6: Container Orchestration with Kubernetes

## Why Single-Host Containers Fail at Scale

Managing a handful of containers manually via `docker run` or multi-container YAML with **Docker Compose** (`docker compose up -d`) works on a single host, **but breaks down in production**:

- A single host failure takes down every container on that machine (**Single Point of Failure**).
- Manual scaling is slow and error-prone; crashed containers have no automatic cluster-wide recovery; resource utilisation across machines is inefficient.
- **Five Cluster Problems Container Orchestration Must Solve:**
  1. Which host node should run which container? (**Scheduling**)
  2. How do containers find and talk to each other dynamically? (**Service Discovery & Load Balancing**)
  3. What happens when a container or host node crashes? (**Self-Healing**)
  4. How do we ship new versions with zero downtime? (**Rolling Updates & Rollbacks**)
  5. How do we scale capacity up and down automatically? (**Horizontal Scaling**)

### Imperative vs Declarative Operations

| Approach | How It Works | Example & Resilience |
| :--- | :--- | :--- |
| **Imperative** | Tell the system **how** step-by-step | `docker run nginx`, `docker network create`; manual state management — if a container dies, nothing restarts it unless you intervene |
| **Declarative** | Tell the system **what desired state** you want (YAML/JSON) | Cloud-native platforms continuously run **reconciliation control loops** comparing actual state vs desired state, yielding **self-healing by default** |

* * *

## Introduction to Kubernetes

- **Origin & Governance:** Open-sourced by **Google in 2014** (inspired by Google's internal **Borg** cluster manager), now maintained by the **Cloud Native Computing Foundation (CNCF)**.
- **Five Key Characteristics:** **Portable** (runs anywhere), **Extensible** (plugin ecosystem), **Self-healing**, **Scalable** (thousands of nodes), and **Declarative** (YAML/JSON).
- **Kubernetes as an Abstraction:** Developers stop managing individual container lifecycles, manual routing, storage attachment, load balancers, and health-check scripts — instead declaring *what applications to run*, *how many replicas*, *resource needs*, and *network policies*.
- **Ecosystem Landscape (150+ CNCF Projects):**
  - **Managed Cloud Services:** Amazon **EKS**, Google **GKE**, Azure **AKS**
  - **CI/CD & GitOps:** GitLab, Jenkins, **Argo CD**, **Flux**
  - **Service Mesh:** **Istio**, **Linkerd**
  - **Observability:** **Prometheus**, **Grafana**, **Jaeger**
  - **Security:** **Falco**, **OPA**, **Cert-Manager**

* * *

## Kubernetes Cluster Architecture

A Kubernetes cluster splits cleanly into a **Control Plane** (makes cluster decisions) and **Worker Nodes** (execute application workloads):

```
+-------------------------------------------------------------------+
|                         CONTROL PLANE                             |
|  +-----------------+   +--------------+   +--------------------+  |
|  | kube-apiserver  |<->|     etcd     |   |   kube-scheduler   |  |
|  | (REST Front-end)|   | (KV State DB)|   |  (Pod Placement)   |  |
|  +--------+--------+   +--------------+   +---------+----------+  |
|           ^                                         |             |
|           |       +--------------------------+      |             |
|           +------>| kube-controller-manager  |<-----+             |
|           |       | (Reconciliation Loops)   |                    |
+-----------|-------+--------------------------+--------------------+
            |
     +------+-----------------------------+
     v                                    v
+-------------------------+    +-------------------------+
|      WORKER NODE 1      |    |      WORKER NODE 2      |
|  kubelet | kube-proxy   |    |  kubelet | kube-proxy   |
|  CRI Runtime (containerd)|   |  CRI Runtime (containerd)|
|  [ Pod A ]   [ Pod B ]  |    |  [ Pod C ]   [ Pod D ]  |
+-------------------------+    +-------------------------+
```

### Control Plane Components

- **`kube-apiserver` (API Server):** RESTful front-end for every cluster operation; handles authentication and authorisation; the **only component that communicates directly with `etcd`**.
- **`etcd`:** Distributed, highly available (typically 3--5 replicas) key-value store serving as the **single source of truth** for all cluster state (pods, services, ConfigMaps, Secrets).
- **`kube-scheduler` (Scheduler):** Watches for newly created unassigned Pods and picks the best worker node based on CPU/memory requirements, affinity rules, and constraints.
- **`kube-controller-manager` (Controller Manager):** Runs continuous reconciliation **control loops** (e.g., Node Controller, ReplicaSet Controller) that observe actual state via the API Server and drive it toward desired state.

### Worker Node Components

- **`kubelet`:** Node-level agent running on every worker node; communicates with the container runtime to manage Pod container lifecycles and reports Pod/node health back to the Control Plane.
- **Container Runtime:** Executes containers via the **Kubernetes CRI (Container Runtime Interface)** — e.g., **`containerd`**, **`CRI-O`**.
- **`kube-proxy`:** Network proxy on every node maintaining network rules that route traffic between Pods across nodes and between Pods and external networks.

* * *

## Core Kubernetes Objects

| Object | Role in Kubernetes | Key YAML Fields & Behaviour |
| :--- | :--- | :--- |
| **Pod** | **Smallest deployable unit** in Kubernetes | One or more co-located, co-scheduled containers sharing the **same network namespace (IP)**, storage volumes, and lifecycle |
| **ReplicaSet** | Maintains a desired number of healthy Pod replicas | Uses `replicas` and `selector.matchLabels` to recreate crashed Pods and delete excess Pods (**basis of fault tolerance**) |
| **Deployment** | Higher-level declarative controller managing ReplicaSets and Pods | Standard workload object; supports **Rolling Updates** (`maxUnavailable`, `maxSurge`), revision history, and instant rollbacks |
| **Service** | Stable networking & load-balancing abstraction over ephemeral Pods | Provides a fixed DNS name and distributes traffic across matching Pod labels; types: **`ClusterIP`**, **`NodePort`**, **`LoadBalancer`**, **`ExternalName`** |
| **ConfigMap** | Stores non-confidential key-value configuration data | Separates environment config (URLs, log levels) from container images |
| **Secret** | Stores sensitive credentials (base64-encoded / encrypted at rest) | Injects passwords, keys, and tokens securely into Pods (`type: Opaque`) |

### Declarative Deployment and Service Example

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: nginx-deployment
spec:
  replicas: 3
  strategy:
    type: RollingUpdate
    rollingUpdate:
      maxUnavailable: 1
      maxSurge: 1
  selector:
    matchLabels:
      app: nginx
  template:
    metadata:
      labels:
        app: nginx
    spec:
      containers:
        - name: nginx
          image: nginx:1.25
          ports:
            - containerPort: 80
```


* * *

# Week 7: Observability in Cloud-Native Systems

## Why Traditional Debugging Breaks Down in Cloud-Native Environments

- **Traditional Monolith Debugging:** On a single server, engineers simply ran `ssh production-server`, `tail -f /var/log/application.log`, `top`, `df -h`, and `sudo systemctl restart application`.
- **Why This Fails in Kubernetes & Microservices:**
  - With 50+ microservices, 200+ auto-scaling container instances, and multiple Availability Zones, containers are **ephemeral**—logs disappear when crashed Pods restart, a single user request traverses dozens of services, and the failing container may no longer exist when an engineer investigates.
- **Flying Blind vs Observability:** Without observability, incidents are discovered by users, Mean Time to Resolution (MTTR) is long, and debugging relies on guesswork. With observability, teams receive proactive alerts before users notice, isolate root causes in minutes, and plan capacity using real data.

* * *

## Monitoring vs Observability (Known Unknowns vs Unknown Unknowns)

- **Control Theory Origin:** A system is **observable** if its internal state can be inferred solely by examining its external outputs.

| Dimension | **Monitoring** | **Observability** |
| :--- | :--- | :--- |
| **Core Question Answered** | Tells you **that** something is wrong | Helps you understand **why** something is wrong |
| **Problem Space** | **Known Unknowns** — questions anticipated in advance (e.g., CPU $> 80\%$, p99 latency, $> 10$ errors/min) | **Unknown Unknowns** — unanticipated failures (e.g., *"Why did request X take 5s only on Tuesday for German users?"*) |
| **Mechanism** | Predefined thresholds, health checks, and static alerts | Rich, high-dimensional telemetry enabling open-ended exploration |

* * *

## The Three Pillars of Observability

Cloud-native observability combines three complementary telemetry signals: **Metrics**, **Logs**, and **Distributed Traces**.

### Pillar One: Metrics

- **Definition:** Aggregated numerical measurements recorded over time (time-series data) with small storage footprint, fast dashboards, and continuous alerting (e.g., $1{,}523$ req/min, $2.3\%$ `5xx` error rate, latency `p50 = 45ms`, `p95 = 230ms`, `p99 = 890ms`).
- **Four Core Metric Types:**

  | Metric Type | Behaviour | Examples & Notes |
  | :--- | :--- | :--- |
  | **Counter** | Monotonically increasing value (resets only on restart) | Total requests served, total errors, bytes transferred; use `rate()` to measure change over time |
  | **Gauge** | Point-in-time value that can go up or down | Current memory usage, active connections, queue depth |
  | **Histogram** | Buckets observations into configurable ranges | Request latency or response size distributions; supports server-side percentile aggregation across pods |
  | **Summary** | Pre-calculated client-side quantiles/percentiles | Similar to histogram, but calculated on the client and **cannot be aggregated** across multiple instances |

### Pillar Two: Logs

- **Definition:** Immutable, timestamped records of discrete events providing rich local context (searchable, but high storage volume).
- **Structured (JSON) vs Unstructured Logs:**
  - *Unstructured:* `2024-03-15 10:23:45 ERROR Failed to fetch book 978-0-13-235088-4: timeout` — human-readable but hard to parse programmatically.
  - *Structured (Cloud-Native Standard):* `{"timestamp":"2024-03-15T10:23:45Z","level":"ERROR","bookId":"978-0-13-235088-4","error":"timeout"}` — machine-parseable, filterable, and schema-consistent.
- **Standard Log Severity Levels (Lowest to Highest):**
  - **`TRACE`** (fine-grained diagnostics, off in prod) $\to$ **`DEBUG`** (developer diagnostics) $\to$ **`INFO`** (normal operational lifecycle; typical production default) $\to$ **`WARN`** (retries/degraded state) $\to$ **`ERROR`** (operation failed, service running) $\to$ **`FATAL`** (critical crash terminating service).

### Pillar Three: Distributed Traces

- **Definition:** Tracks the complete end-to-end journey of a single request as it propagates across distributed services.
- **Anatomy of a Trace and Span:**
  - A **Trace** represents the entire request journey (identified by a globally unique **Trace ID**).
  - A **Span** represents one single operation within the trace (API Gateway $\to$ `catalog-service` $\to$ DB query $\to$ `inventory-service`), forming a parent-child tree.
  - Each Span records: **Trace ID**, **Span ID**, **Parent Span ID**, **Operation name**, **Start time & duration**, **Tags/attributes**, and **Events/logs**.
- **W3C Trace Context Propagation:** Tracing libraries automatically propagate trace metadata across HTTP/gRPC/messaging boundaries using standard W3C headers:

```http
GET /api/inventory HTTP/1.1
Host: inventory-service
traceparent: 00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01
tracestate: congo=t61rcWkgMzE
```

### Correlating All Three Pillars

| Investigative Question | Metrics | Logs | Traces |
| :--- | :---: | :---: | :---: |
| **Is there a problem?** | Yes | | |
| **Where is the problem?** | | Yes | Yes |
| **What exactly happened?** | | Yes | |
| **How did we get here?** | | | Yes |
| **What is the user/system impact?** | Yes | | |

- **End-to-End Correlation Workflow:** Alert fires on high error-rate **metric** $\to$ narrow down affected endpoint/window $\to$ query **logs** for that endpoint to extract **`trace_id`** $\to$ open **trace** waterfall to pinpoint the exact slow DB query or failing downstream microservice. Requires **consistent UTC timestamps**, **shared Trace IDs in logs**, and a **unified query UI**.

* * *

## The Observability Pipeline, Tool Landscape, and the LGTM Stack

### Six Fundamental Stages of Every Observability Pipeline

1. **Instrumentation:** How applications emit telemetry (e.g., **OpenTelemetry** vendor-neutral APIs/SDKs).
2. **Collection:** Gathering/scraping telemetry from pods and hosts (buffering during outages, sampling traces).
3. **Storage:** Durable compressed time-series/log/trace storage with configurable retention and downsampling.
4. **Querying:** Filtering by labels/dimensions, calculating rates/percentiles, regex/full-text log search, trace lookup.
5. **Visualisation:** Unified dashboards, trace timelines, and ad-hoc exploration.
6. **Alerting:** Continuous condition evaluation with routing to on-call teams while avoiding false-positive alert fatigue.

### Tool Landscape Across Pillars

| Pillar / Layer | Open-Source Standard Tools | Commercial / Cloud-Native Tools |
| :--- | :--- | :--- |
| **Metrics** | **Prometheus** (pull-based, PromQL, K8s standard), InfluxDB (push-based), Graphite, VictoriaMetrics | Datadog, AWS CloudWatch, Azure Monitor, New Relic, Dynatrace, Splunk |
| **Logs** | **Grafana Loki** (label-indexed, cost-effective), Elasticsearch / ELK Stack (full-text indexed, resource-heavy), Fluentd / Fluent Bit (log shippers) | Splunk, AWS CloudWatch Logs, Azure Log Analytics, Datadog Logs, Sumo Logic |
| **Traces** | **Grafana Tempo**, **Jaeger** (Uber), **Zipkin** (Twitter), **OpenTelemetry Collector** | AWS X-Ray, Azure Application Insights, Datadog APM, Honeycomb |
| **Visualisation** | **Grafana** (de facto multi-datasource frontend), Kibana (ELK) | CloudWatch Dashboards, Azure Monitor Workbooks, Datadog, Splunk |

### The LGTM Stack (Grafana Labs Open-Source Ecosystem)

- **`L` — Loki:** Label-indexed log aggregation (*"Prometheus for logs"*).
- **`G` — Grafana:** Unified visualisation, cross-pillar correlation, dashboards, and alerting.
- **`T` — Tempo:** Scalable distributed trace storage.
- **`M` — Mimir (or Prometheus):** Scalable time-series metrics storage and querying.
- **Why LGTM Is Popular:** Fully open source (avoids vendor lock-in), consistent label-based cloud-native philosophy, native Kubernetes support, and seamless jump-links between metrics, logs, and traces inside one Grafana UI.

* * *

# Week 8: Continuous Integration, Continuous Delivery, and GitOps

## Problems with Manual Deployment and Long Feedback Loops

- **Brittle Manual Workflow:** Write code $\to$ run tests manually (sometimes) $\to$ build locally $\to$ FTP/SCP files $\to$ SSH to stop old version $\to$ start new version and hope it works.
- **Three Structural Failure Modes:**
  1. **"Works on my machine":** Environment drift and missing dependencies surface only in production.
  2. **Human error:** Wrong artefact version deployed or manual step skipped.
  3. **Slow, risky big-bang releases:** Fear of stressful deployments causes teams to deploy infrequently, which bundles larger changes together—ironically **increasing** risk and creating multi-week feedback loops where context is lost.

* * *

## Continuous Integration (CI), Delivery, and Deployment (CD)

### Continuous Integration (CI)

- **Definition:** A development practice where developers integrate code frequently (at least daily) into a shared repository, with **every integration automatically verified by builds and automated tests**.
- **Core Principles:** Integrate frequently, run automated verification on every push, **fix broken builds immediately**, and keep the build fast.
- **Key Benefits:** Early bug detection within minutes, elimination of end-of-sprint *"merge hell"*, a `main` branch that is always buildable, and codified (not tribal) build steps.

### Continuous Delivery vs Continuous Deployment

| Dimension | **Continuous Delivery** | **Continuous Deployment** |
| :--- | :--- | :--- |
| **Deployment Readiness** | Every passing change is packaged and **deployable** at any time | Every passing change is **automatically deployed** to production |
| **Production Gate** | Requires a **human manual approval** ("push-button" release) | **Zero manual gates** — fully automated end-to-end |
| **Prerequisites** | Automated build, test, and staging verification | Extremely high automated test confidence, observability, and rollback automation |

### The Four-Stage Deployment Pipeline and 12-Factor Alignment

```
Source Code ---> [ 1. Build ] ---> [ 2. Test ] ---> [ 3. Package ] ---> [ 4. Deploy ]
                 Compile &         Unit, Int,       Build Container     Pull Image,
                 Resolve Deps      Quality Checks   Tag & Push Registry Rollout & Verify
```

- **Four 12-Factor / 15-Factor Principles Embodied by CI/CD:**
  - **Factor I (Codebase):** One codebase tracked in version control; many deploys from the same codebase.
  - **Factor III (Config):** Store environment-specific config in the environment so the exact same image runs everywhere.
  - **Factor V (Build, Release, Run):** Strict separation—**Build** produces an immutable container image; **Release** combines that image + environment config; **Run** executes the release.
  - **Factor X (Dev/Prod Parity):** Keep dev, staging, and production as identical as possible by promoting the exact same container image across all stages.

* * *

## GitHub Actions and Container Registry Practices

### GitHub Actions Core Concepts

- **Workflow:** Automated CI/CD process defined in YAML (under `.github/workflows/`).
- **Event (Trigger):** What starts a workflow — `push`, `pull_request`, `schedule` (cron), `workflow_dispatch` (manual), or `release` (supports branch and `paths` filters).
- **Job:** Group of steps executing on a fresh runner (`runs-on: ubuntu-latest`); jobs run **in parallel by default** unless ordered via **`needs:`**.
- **Step & Action:** An individual shell `run:` command or reusable `uses:` **Action** (e.g., `actions/checkout@v4`, `docker/build-push-action@v5`).
- **Secrets Management:** Never hardcode credentials in YAML; store them in GitHub Repository Secrets (`${{ secrets.EC2_SSH_KEY }}`), which GitHub automatically masks in workflow logs.

```yaml
name: CI Pipeline
on:
  push:
    branches: [main]
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: Run tests
        run: ./gradlew test
  package:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: docker/build-push-action@v5
        with:
          push: true
          tags: |
            ghcr.io/user/app:latest
            ghcr.io/user/app:${{ github.sha }}
```

### Container Registries and Image Tagging Strategies

- **Major Registries:** Docker Hub, **GitHub Container Registry (`ghcr.io`)**, Amazon **ECR**, Google Container Registry / Artifact Registry, and Azure Container Registry (ACR).
- **Tagging Best Practices:**
  - **Avoid relying on `:latest` in production** (mutable, obscures what version is actually running, breaks clean rollbacks).
  - Tag images with **Semantic Versions (`v1.2.3`)** and/or the **Git Commit SHA (`${{ github.sha }}`)** for exact end-to-end code traceability.

* * *

## GitOps: Pull-Based Declarative Deployment

- **Origin & Core Definition:** Coined by **Weaveworks (2017)**, **GitOps** treats **Git as the single source of truth** for both infrastructure and application deployments (*"If it's not in Git, it doesn't exist"*).

### Four Principles of GitOps

1. **Declarative Configuration:** The entire desired system state is expressed declaratively (Kubernetes manifests / Helm / Kustomize).
2. **Versioned and Immutable:** Git preserves full history; every change is peer-reviewed, auditable, and instantly reversible via `git revert`.
3. **Pulled Automatically:** An in-cluster software agent pulls approved changes from Git automatically.
4. **Continuously Reconciled:** The agent continuously compares live cluster state against Git desired state and automatically corrects **configuration drift** (even reverting manual `kubectl edit` changes!).

### Push-Based CI/CD vs Pull-Based GitOps

| Aspect | **Traditional CI/CD (Push Model)** | **GitOps (Pull Model)** |
| :--- | :--- | :--- |
| **How Changes Apply** | External CI pipeline connects directly into the cluster and pushes manifests | CI updates image tag in Git; an **in-cluster agent** detects and pulls the change locally |
| **Security Posture** | External CI runner must hold powerful cluster admin credentials | **Superior security** — cluster credentials never leave the cluster; no external push access needed |
| **Drift Handling** | Manual cluster edits persist undetected until next deployment | **Self-healing drift detection** automatically restores Git state |

### Leading CNCF Graduated GitOps Tools

- **Argo CD:** Rich web UI for visualising sync status, application-centric model, built-in SSO and RBAC — ideal for teams adopting GitOps.
- **Flux CD:** Lightweight, CLI-driven, modular architecture with tight Helm/Kustomize integration — favoured by platform engineering teams.

* * *

# Week 9: Building Decoupled Architectures (AWS SQS, SNS, and Amazon MQ)

## Tight Coupling vs Loose Coupling in Cloud Architectures

### Failure Modes of Tightly Coupled Architectures

- **Synchronous Three-Tier Tight Coupling:** Every web server talks directly and synchronously to specific application server instances. Adding a new server requires updating hardcoded connections in code, and a single application server outage cascades across all connected web servers.
- **Intra-Application Monolith Coupling:** When Finance, Image Transcoding, and Calculations run inside one monolithic server, a crash or memory spike in transcoding brings down the entire application.

### Synchronous vs Asynchronous Loose Coupling

Loose coupling removes direct dependencies by inserting an **intermediary abstraction** between producers and consumers:

```
                  SOLUTIONS FOR LOOSE COUPLING
                 /                            \
         Synchronous                       Asynchronous
        /           \                     /            \
  Infrastructure  Application       Queue-Based     Topic-Based
   Level: ELB     Level:            (1-to-1)        (1-to-Many)
  (ALB / NLB)     Microservices     Amazon SQS      Amazon SNS
                                           \        /
                                            Amazon MQ
                                    (Both Queues & Topics)
```

* * *

## Decoupling Applications with Amazon SQS

- **Point-to-Point Messaging Model:** A **Producer** puts messages onto a **Message Queue**, and a **Consumer** actively **pulls** messages from the queue (`1-to-1` work distribution).
- **Amazon Simple Queue Service (SQS):** Fully managed, highly available, durable, secure, and elastically scalable message-queueing service.

### Core SQS Components and Parameters

- **Message:** Payload up to **`256 KB`**; remains durably stored in the queue until explicitly deleted by a consumer or until the **Message Retention Period** expires.
- **Dead-Letter Queue (DLQ):** Associated with a source queue (via a **redrive policy** setting maximum receives) to isolate "poison pill" messages that repeatedly fail processing so they can be inspected without blocking healthy traffic.
- **Visibility Timeout:** When a consumer receives a message, SQS hides that message from all other consumers for the **visibility timeout** duration while it is processed. If the consumer completes processing and calls `DeleteMessage` before the timer expires, the message is removed permanently; if the consumer crashes, the timer expires and the message becomes visible again for another worker to retry.
- **Short Polling vs Long Polling (`ReceiveMessageWaitTimeSeconds`):**
  - **Short Polling (`wait time = 0`):** Immediately queries a subset of SQS servers and returns—frequently returning **empty responses** and increasing request costs.
  - **Long Polling (`wait time > 0`, up to `20s`):** Holds the connection open until a message arrives or the wait timer expires, **minimising empty responses and reducing SQS API costs**.

### Standard Queues vs FIFO Queues

| Feature | **SQS Standard Queue** | **SQS FIFO Queue** |
| :--- | :--- | :--- |
| **Delivery Guarantee** | **At-least-once** delivery (occasional duplicate possible) | **Exactly-once** processing (built-in deduplication) |
| **Message Ordering** | **Best-effort** ordering (may arrive out of order) | Strict **First-In, First-Out (FIFO)** ordering |
| **Throughput** | **Nearly unlimited** transactions per second | High throughput (capped compared to Standard) |

### Four Primary Amazon SQS Use Cases

1. **Work Queues:** Decouple distributed producers and consumers operating at different speeds.
2. **Buffering and Batch Operations:** Absorb sudden traffic spikes smoothly or batch work for off-peak processing.
3. **Request Offloading:** Move slow tasks (e.g., image transcoding, report generation) off synchronous user-facing request paths.
4. **Triggering Amazon EC2 Auto Scaling:** Scale consumer worker fleets automatically based on SQS queue depth metrics.

* * *

## Decoupling Applications with Amazon SNS

- **Publish/Subscribe (Pub/Sub) Messaging Model:** A **Publisher** sends a single message to a **Topic**, which immediately **pushes (fans out)** copies of that message asynchronously to all subscribed **Subscribers** (`1-to-Many`) without the publisher knowing who the subscribers are.
- **Seven Supported SNS Subscriber Types:**
  1. Email destination
  2. Mobile SMS text messaging
  3. Mobile push notification endpoints
  4. HTTP / HTTPS webhook endpoints (supports custom delivery retry policies)
  5. AWS Lambda functions
  6. **Amazon SQS queues** (classic **SNS-to-SQS Fanout Pattern**)
  7. Amazon Kinesis Data Firehose delivery streams
- **Key Operational Considerations:** Single published message has **no recall option** once published; choose **Standard Topics** when ordering does not matter or **FIFO Topics** (paired with SQS FIFO queues) when strict ordering is mandatory.

### The SNS + SQS Fanout Architecture Pattern (Image Upload Example)

```
Mobile Upload -> [S3 Bucket] -> Event -> [SNS Topic: ImageUploaded]
                                           /          |          \
                                          v           v           v
                                 [SQS: Mobile] [SQS: Thumb]  [SQS: Web]
                                       |             |            |
                                       v             v            v
                                  [ASG Mobile]  [ASG Thumb]  [ASG Web]
                                       \             |            /
                                        v            v           v
                                        [S3 Bucket: Converted Images]
```

- Combining SNS (fanout) with per-consumer SQS queues gives both **1-to-many broadcast** AND **durable persistence + independent Auto Scaling per consumer tier**!

### Amazon SNS vs Amazon SQS Comparison

| Dimension | **Amazon SNS** | **Amazon SQS** |
| :--- | :--- | :--- |
| **Messaging Model** | Publisher--Subscriber (Pub/Sub) | Producer--Consumer (Point-to-Point) |
| **Distribution Model** | **One-to-many** (Fanout) | **One-to-one** |
| **Delivery Mechanism** | **Push** (passive subscribers) | **Pull** (active polling consumers) |
| **Message Persistence** | **No** (transient delivery) | **Yes** (durable retention until deleted/expired) |

* * *

## Decoupling Hybrid Applications with Amazon MQ

- **What Amazon MQ Is:** A fully managed message broker service for running **Apache ActiveMQ** or **RabbitMQ** in the AWS Cloud.
- **When to Choose Amazon MQ Over SQS/SNS:**
  - Supports **both queue-based and topic-based** messaging over **open industry-standard messaging protocols/APIs** (JMS, AMQP, MQTT, OpenWire, STOMP).
  - Ideal for **migrating existing on-premises message brokers** to AWS or integrating **hybrid cloud** corporate data-centre applications without rewriting application messaging code.

### Choosing the Right AWS Decoupling Service

| Criterion | **Amazon SQS** | **Amazon SNS** | **Amazon MQ** |
| :--- | :--- | :--- | :--- |
| **Best Applicability** | Cloud-native / cloud-centred apps | Cloud-native event/notification fanout | **Hybrid cloud** & legacy **broker migration** |
| **Messaging Model** | Producer--Consumer | Publisher--Subscriber | **Both** Producer--Consumer & Pub/Sub |
| **Programming API** | AWS SQS API | AWS SNS API | Industry-standard broker APIs (ActiveMQ / RabbitMQ) |
| **Pricing Model** | Pay per request | Pay per request | **Pay per broker-instance hour + per GB storage** |

- **Sample Exam Check (SQS Polling):** *To keep empty responses from SQS polling requests to a minimum, what should an architect configure?* $\to$ **Increase the `ReceiveMessageWaitTimeSeconds` (receive message wait time) for the queue** to enable **Long Polling** (rather than changing retention period, visibility timeout, or DLQ max receives).

* * *

# Week 10: Serverless Computing and Microservices with AWS Lambda and Containers

## Thinking Serverless on AWS

### Five Core Benefits of Serverless Architectures

1. **No Server Management:** Zero OS patching, instance provisioning, or cluster capacity planning.
2. **Pay-for-Value Billing:** Pay strictly for actual execution requests, duration, or storage consumed—never for idle servers.
3. **Continuous Automatic Scaling:** Scales seamlessly from zero to peak load without manual Auto Scaling Groups.
4. **Built-In High Availability & Fault Tolerance:** Redundancy across Availability Zones is managed natively by AWS.
5. **Natural Fit for Event-Driven & Microservice Architectures.**

### AWS Serverless Service Landscape

| Layer | AWS Serverless Services |
| :--- | :--- |
| **Compute** | **AWS Lambda**, **Lambda@Edge**, **AWS Fargate** |
| **Authentication** | **Amazon Cognito** |
| **Web Hosting & CDN** | **AWS Amplify**, **Amazon CloudFront** |
| **Application Integration** | **Amazon API Gateway**, **AWS AppSync**, **Amazon SQS**, **Amazon SNS**, **Amazon EventBridge**, **AWS Step Functions** |
| **Data Stores** | **Amazon S3**, **Amazon EFS**, **Amazon DynamoDB**, **Amazon Aurora Serverless**, **Amazon Neptune Serverless**, **Amazon Redshift Serverless**, **Amazon OpenSearch Serverless** |

* * *

## Architecting Microservices

### Two Defining Characteristics of a Microservice

- **Autonomous:** Developed, deployed, and scaled independently without affecting sibling services; shares **no code** with other microservices; communicates strictly over **well-defined APIs**.
- **Specialized:** Performs **one single business function** (e.g., decomposing a monolith into `User service`, `Topic service`, `Message service`); owned by a small team free to pick its own tech stack; **stateless**; owns **its own isolated data store**.
- **Six Key Benefits of Microservices:** **Team agility**, **Reusable code**, **Flexible independent scaling**, **Technological freedom**, **Resilience** (isolated failure blast radius), and **Simplified deployment**.

### Three Common AWS Microservice Serverless Patterns

1. **RESTful APIs:** `Amazon API Gateway` $\to$ `AWS Lambda` $\to$ Serverless Data Store (e.g., DynamoDB).
2. **Serverless Containers:** `Amazon API Gateway` / `Application Load Balancer` $\to$ `AWS Fargate` $\to$ Serverless Data Store.
3. **Streaming Pipelines:** `Amazon Kinesis` $\to$ `AWS Lambda` $\to$ Serverless Data Store.

* * *

## Building Serverless Applications with AWS Lambda

### Operational Task Comparison: VPC Server vs Serverless

| Operational Task | Server in a VPC (EC2) | Serverless (Lambda) |
| :--- | :---: | :---: |
| Configure instance / Update OS / Install runtime platform | **Yes** | **No** (AWS managed) |
| Configure auto-scaling, load balancing, & instance security | **Yes** | **No** (AWS managed) |
| **Build & deploy apps** + **Monitor & maintain app logic** | **Yes** | **Yes** (Shared responsibility) |

### AWS Lambda Technical Fundamentals

- **Execution Configuration:** Choose runtime language, allocated **memory** (up to **`10 GB`**), and **timeout** (maximum execution duration is **`15 minutes`**).
- **Packaging:** Deploy code as a `.zip` archive or as a **container image**.
- **Deployment & Networking Locations:**
  - Runs inside an AWS Lambda-managed VPC by default; can be configured to attach to **your own VPC** to reach private resources (such as an Amazon RDS database on a private subnet).
  - Can run globally close to end users as **`Lambda@Edge`** inside **Amazon CloudFront** regional edge caches.
- **IAM Execution Role:** Grants the Lambda function least-privilege permissions to access other AWS services (such as reading S3 objects, writing to DynamoDB, or publishing to SNS).
- **Lambda Layers:** Reusable packages of shared libraries, dependencies, or custom runtimes shared across multiple Lambda functions in a Region—keeping individual function deployment packages small and maintainable.

### Three Lambda Invocation Models

1. **Synchronous Processing:** Caller waits for immediate response — e.g., **API Gateway**, **Lambda Function URL** (web apps, APIs, microservices, ML inference).
2. **Asynchronous Processing:** AWS queues the event and invokes Lambda in the background — e.g., **Amazon S3 object uploads**, **SNS notifications**, **scheduled EventBridge cron events**, image/video transformations.
3. **Event Source Mappings (Queues & Streams):** Lambda service actively polls **Amazon SQS queues**, **Amazon Kinesis**, or **DynamoDB Streams** in batches and invokes the function.

### Python Lambda Handler Anatomy

```python
import json

def lambda_handler(event, context):
    # event: JSON input payload + invoking AWS service metadata
    # context: runtime info (function name, remaining time, memory limit)
    length = event["length"]
    width = event["width"]
    area = calculate_area(length, width)
    return json.dumps({"area": area})

def calculate_area(length, width):
    return length * width
```

* * *

## Building Microservices with AWS Container Services

### When to Choose Containers Over AWS Lambda

| Constraint / Factor | Why Containers Are Chosen Instead of Lambda |
| :--- | :--- |
| **Execution Duration $> 15$ Minutes** | Lambda hard-caps execution at 15 minutes; long-running batch jobs or stateful services need containers |
| **Memory $> 10\text{ GB}$** | Memory-intensive workloads exceeding Lambda's 10 GB ceiling require containers |
| **Migrating Legacy Applications** | Lift-and-shift existing on-premises or EC2 workloads into containers without full serverless refactoring |
| **Cost Profile (Steady 24/7 Load)** | Containers run continuously at predictable fixed cost, whereas Lambda cost scales linearly with invocations $\times$ duration $\times$ memory |

### AWS Container Service Ecosystem

- **Container Registry:** **Amazon Elastic Container Registry (Amazon ECR)** — managed private/public Docker/OCI image repository.
- **Container Orchestrators:**
  - **Amazon ECS (Elastic Container Service):** AWS-native orchestrator using **Task Definitions**, **Tasks**, and **Services**.
  - **Amazon EKS (Elastic Kubernetes Service):** Managed upstream **Kubernetes** control plane using **PodSpecs**, **Pods**, **Deployments/ReplicaSets**, and **Services**.
- **Compute Launch Options:** **Amazon EC2** (you manage underlying host nodes), **AWS Fargate** (serverless container compute), or **AWS Lambda** (container images for event-driven functions).

### Benefits of AWS Fargate (Serverless Container Compute)

- **No Cluster or Server Management:** Zero EC2 provisioning, OS patching, or bin-packing cluster optimisation.
- **Per-Second Billing:** Pay strictly for vCPU and memory resources consumed by running tasks/pods.
- **Automatic Scaling:** Dynamically scales tasks/pods based on CPU, memory, or custom metrics.
- **Works with Both ECS and EKS:** Ideal for teams adopting containers without managing Kubernetes/EC2 worker infrastructure.

### Comparing Amazon ECS vs Amazon EKS

| Dimension | **Amazon ECS** | **Amazon EKS** |
| :--- | :--- | :--- |
| **Complexity** | Simplifies cluster creation, IAM integration, and maintenance | Exposes full Kubernetes control plane with steeper operational complexity |
| **Scaling** | Streamlined AWS-native automated scaling | Requires Kubernetes/Auto Scaling Group configuration |
| **Toolset** | AWS-native ECS CLI/API toolset | Standard open-source Kubernetes ecosystem (`kubectl`, Helm, CNCF tools) |
| **Best Team Fit** | Teams new to container orchestration or standardised on AWS | Teams already experienced with Kubernetes or requiring multi-cloud portability |

- **Sample Exam Check (Refactoring a Monolith with ECS):** *What is the most effective use of Amazon ECS when refactoring a monolithic application into microservices?* $\to$ **Create services that each provide a distinct business function, and run each service in its own separate container managed by Amazon ECS** (never cram multiple services into one container or simply lift the unsplit monolith into one container).

* * *

# Week 11: Serverless Orchestration, API Gateway, and Well-Architected Serverless Systems

## Orchestrating Microservices with AWS Step Functions

### Challenges of Coordinating Distributed Microservices

When business workflows span multiple stateless microservices, developers face hard coordination problems: chaining sequential and parallel dependencies, retrying transient errors/timeouts, maintaining workflow state across stateless functions, passing/filtering intermediate payloads, and troubleshooting failures.

### What AWS Step Functions Provides

- A **serverless workflow orchestration service** using **state machines (workflows)** composed of event-driven **states (steps)**.
- Automatically manages workflow state persistence, checkpoints, restarts, built-in **`try-catch-finally`** error handling, exponential retries, and payload filtering/transformation between AWS services.
- **Six Core Coordination Patterns:** (1) Sequential tasks, (2) Parallel branches, (3) `try-catch-finally` error handling, (4) Conditional branching based on data (`Choice`), (5) Dynamic parallel processing over datasets (`Map`), and (6) Automatic retry of failed tasks.
- **Primary Use Cases:** Microservice orchestrations, ETL data processing, ML pipelines, and security automation.

### Standard Workflows vs Express Workflows

| Dimension | **Standard Workflows** | **Express Workflows** |
| :--- | :--- | :--- |
| **Duration** | **Long-running** (up to 1 year; supports human approval callbacks) | **Short-running** (up to 5 minutes; no Activities) |
| **Execution History** | Full visual execution history in Step Functions console | Execution results logged to **Amazon CloudWatch Logs** |
| **Processing Model** | Asynchronous only | **Synchronous and asynchronous** |
| **Execution Semantics** | **Exactly-once** | Synchronous: **At-least-once**; Asynchronous: **At-most-once** |
| **State Persistence** | Persisted at **every state transition** | **Not** persisted at every state transition |
| **Pricing Model** | Charged per **state transition** | Charged per **workflow request count and duration** |

### State Machine State Types and Amazon States Language (ASL)

| State Category | State Types & Behaviour |
| :--- | :--- |
| **Work States** | **`Task`** (invokes an AWS service like Lambda/DynamoDB/SQS), **`Activity`** (worker hosted anywhere polling via HTTP), **`Pass`** (passes/transforms data), **`Wait`** (delays execution for a duration/timestamp), and **Wait for Callback Token** (pauses workflow until an external system or human approver returns a callback token) |
| **Transition States** | **`Choice`** (if/else conditional routing), **`Parallel`** (fixed concurrent branches of nested state machines), **`Map`** (runs a sub-workflow in parallel for every item in an input array) |
| **Stop States** | **`Succeed`** (marks execution successful), **`Fail`** (marks execution failed), or any state carrying **`"End": true`** |

```json
{
  "StartAt": "InvokeWorker",
  "Comment": "Sample Amazon States Language state machine",
  "States": {
    "InvokeWorker": {
      "Type": "Task",
      "Resource": "arn:aws:states:::lambda:invoke",
      "Parameters": {
        "FunctionName": "ALambdaFunction"
      },
      "Next": "CompleteWorkflow"
    },
    "CompleteWorkflow": {
      "Type": "Succeed"
    }
  }
}
```

- **Human-Approval Callback Pattern (Stock Trade Example):** Recommend trade $\to$ `Choice` (human approval required?) $\to$ send approval email & **wait for callback token** $\to$ upon approve/deny callback, execute trade or mark unapproved $\to$ branch to `Trade successful` or `Trade unsuccessful`.

* * *

## Extending Serverless Architectures with Amazon API Gateway

### Why Put an API Gateway in Front of Microservices?

- **Standardise Communication:** Connects polyglot clients/services cleanly while hiding backend complexity.
- **Protect Microservices:** Centralises authentication/authorisation (Cognito, IAM, Lambda authorisers), request schema validation, rate **throttling**, and resource access control.
- **Monetise & Observe:** Usage plans, API keys, per-client billing/metrics, versioning/stages (`dev`/`prod`), and response caching.

### Choosing Between REST, HTTP, and WebSocket APIs

| API Gateway Type | Stateful / Stateless | Key Capabilities & When to Use |
| :--- | :--- | :--- |
| **REST APIs** | Stateless | Full enterprise API management: **usage plans**, payload validation, **private API endpoints**, resource policies, caching, CORS |
| **HTTP APIs** | Stateless | Purpose-built for microservices: **lower latency and lower cost** than REST APIs, supports CORS, JWT/OIDC auth, VPC links, and first-class AWS integrations (SQS, Kinesis, EventBridge, Step Functions) |
| **WebSocket APIs** | **Stateful** | Maintains persistent bidirectional sessions for **real-time applications** (chat, live dashboards, notifications); supports payload validation and data transformations |

### Case Study: Decomposing an Online Shopping Monolith with API Gateway

A monolithic e-commerce application (`Shopping Cart`, `Payment`, `Delivery`) decomposes cleanly into three right-sized AWS architectures behind a unified **Amazon API Gateway HTTP API**:

1. **Shopping Cart Microservice (Pure Serverless):** `API Gateway HTTP API` $\to$ `AWS Lambda` shopping cart function $\to$ `Amazon DynamoDB` shopping cart table.
2. **Payment Microservice (Containerised inside VPC):** `API Gateway HTTP API` $\to$ VPC Link $\to$ `Application Load Balancer` $\to$ `Amazon ECS` Payment containers on EC2 inside a private VPC $\to$ external Banking API + `DynamoDB` payment table.
3. **Delivery Workflow Service (Orchestrated State Machine):** `API Gateway HTTP API` $\to$ **AWS Step Functions Standard Workflow** (`Request order delivery and wait for callback` $\to$ external Inventory/Delivery app returns callback $\to$ `Choice` if delivered: mark delivered & send confirmation; if cancelled: mark cancelled, send cancellation, and **trigger compensating payment refund**!).

* * *

## AWS Well-Architected Serverless Applications Lens

When architecting production serverless workloads, apply six core **AWS Well-Architected** best-practice areas:

| Focus Area | Core Serverless Best Practices |
| :--- | :--- |
| **Failure Management (Reliability)** | Use a **Dead-Letter Queue (DLQ)** to retain, investigate, and retry failed asynchronous transactions; implement compensating **rollback** logic (e.g., Step Functions catch/refund) for failed multi-step transactions |
| **Identity & Access Management (Security)** | Strictly control access to both the **serverless API** (API Gateway authorisers, Cognito, resource policies) and the **serverless application** (least-privilege per-function IAM execution roles) |
| **Data Protection (Security)** | **Encrypt all data in transit (TLS) and at rest (KMS)**; apply secure coding and input validation inside function code |
| **Selection (Performance Efficiency)** | Right-size compute (Lambda memory/CPU tuning, choosing containers when exceeding Lambda limits, using HTTP APIs for low latency) |
| **Cost-Effective Resources (Cost Opt.)** | Optimise function duration, memory allocation, polling (`Long Polling`), and right-size Express vs Standard Step Functions |
| **Optimising Over Time (Cost & Simplicity)** | Use **direct AWS service integrations** (e.g., API Gateway $\to$ SQS/Step Functions/DynamoDB directly without a "glue" Lambda function) wherever available to cut latency and invocation cost |

* * *

## Evolution of a Cloud-Native Architecture: The Café Case Study (V1--V7)

This seven-stage progression illustrates how a real business architecture evolves step by step from a static site into an automated, resilient, serverless-augmented cloud system:

| Version | Business Driver | Technical Architecture Upgrade |
| :---: | :--- | :--- |
| **V1** | Launch a simple static website for a small business | Host static website directly on **Amazon S3** |
| **V2** | Add dynamic online ordering functionality | Deploy web application and database on **Amazon EC2** |
| **V3** | Reduce database maintenance burden and improve data security | Separate web and database tiers; migrate DB to managed **Amazon RDS** in a **private subnet** |
| **V4** | Strengthen network security of the web application | Configure **Amazon VPC** with isolated public and private subnets, route tables, and security groups |
| **V5** | Handle rising traffic spikes with high availability and fault tolerance | Add a **Load Balancer**, **EC2 Auto Scaling**, and distribute compute + RDS across **2 Availability Zones** |
| **V6** | Consistently deploy and replicate infrastructure across AWS Regions | Codify network and app layers in version-controlled **AWS CloudFormation (IaC)** templates and deploy to a second Region |
| **V7** | Improve performance and reduce cost for scheduled business reporting | Deploy event-driven **AWS Lambda** functions (connected to private VPC/RDS + scheduled via EventBridge) to generate daily sales reports without running dedicated reporting servers |
