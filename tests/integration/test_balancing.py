"""Gate for cross-company balancing (SC-005) on the real ParadeDB schema."""

from src.services.modal_models.client import ModalUnavailableError
from src.services.search.service import SearchService

COMPANIES = ("alpha.dev", "beta.dev", "gamma.dev", "delta.dev")


class UnavailableEmbeddings:
    def embed_query(self, query):
        raise ModalUnavailableError("live-database test runs BM25 only")

    def embed_queries(self, queries):
        raise ModalUnavailableError("live-database test runs BM25 only")


def seed_company(repo, domain):
    source = repo.get_or_create_source(domain, name=domain.split(".")[0].title())
    repo.upsert_document(
        source["id"],
        f"https://{domain}/engineering",
        f"{domain} engineering notes",
        f"hash-{domain}",
        chunks=[
            {
                "chunk_text": (
                    f"{domain} explains how latency, scaling and throughput are handled "
                    f"in production system {index}."
                ),
                "heading": "Production notes",
            }
            for index in range(5)
        ],
    )


def test_a_broad_question_spreads_across_companies_without_padding(repo):
    for domain in COMPANIES:
        seed_company(repo, domain)
    service = SearchService(repo=repo, embeddings=UnavailableEmbeddings())
    result = service.search(
        ["latency", "scaling", "throughput"],
        top_k=5,
    )

    companies = [hit["source_domain"] for hit in result.hits]
    ids = [hit["id"] for hit in result.hits]

    assert result.degraded is True
    assert len(result.hits) == 12
    assert len(result.groups) == 3
    assert len(set(companies)) >= 3
    assert all(companies.count(company) <= 3 for company in set(companies))
    assert len(ids) == len(set(ids))


def test_stored_document_urls_skip_disabled_sources(repo):
    for domain in COMPANIES:
        seed_company(repo, domain)
    repo.set_source_enabled("delta.dev", False)

    urls = repo.list_document_urls()

    assert len(urls) == 3
    assert all("delta.dev" not in url for url in urls)
    assert len(repo.list_document_urls(enabled_only=False)) == 4
