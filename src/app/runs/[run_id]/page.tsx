import RunDetail from "./runDetail";

export const dynamic = "force-dynamic";

type Props = { params: Promise<{ run_id: string }> };

export default async function RunDetailPage({ params }: Props) {
  const { run_id: runId } = await params;
  return <RunDetail runId={runId} />;
}
