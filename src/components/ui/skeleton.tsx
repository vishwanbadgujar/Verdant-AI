// Adapted from shadcn/ui (New York) for Verdant's theme tokens.
export default function Skeleton({ className = "", ...props }: React.ComponentProps<"div">) {
  return (
    <div
      data-slot="skeleton"
      className={`animate-pulse rounded-xl bg-[var(--soft)] ${className}`}
      {...props}
    />
  );
}
