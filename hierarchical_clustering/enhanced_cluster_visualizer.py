"""
Enhanced Visualization Tools for Hierarchical Clustering Results.

Provides advanced interactive HTML visualizations using D3.js with multiple view modes,
zoom/pan, search, filtering, and analytics.
"""

from typing import Dict, List, Optional
import json
import math


def _cluster_to_dict(
    cluster,
    all_clusters: Dict,
    item_names: Optional[List[str]] = None,
    cluster_members: Dict = None,
    scores: Optional[List[float]] = None,
) -> dict:
    """
    Convert a cluster tree to a nested dictionary format for D3.js.

    Args:
        cluster: Cluster object to convert
        all_clusters: Dictionary of all clusters by ID
        item_names: Optional list of names for the original items
        cluster_members: Dictionary mapping cluster IDs to member sets
        scores: Optional list of scores for the original items (by index)

    Returns:
        Nested dictionary representing the tree structure
    """
    members = sorted(list(cluster.members))
    member_count = len(members)

    # Get member names if available (store ALL for modal, not just first 10)
    member_info = []
    member_info_tooltip = []  # Separate list for tooltip (limited)
    if item_names:
        for idx in members:  # Get ALL members for modal
            name = item_names[idx] if idx < len(item_names) else f"Item {idx}"
            member_info.append({"id": idx, "name": name})

        # Create limited version for tooltip
        for idx in members[:10]:
            name = item_names[idx] if idx < len(item_names) else f"Item {idx}"
            member_info_tooltip.append({"id": idx, "name": name})

    # Calculate average score if scores are provided
    avg_score = None
    if scores is not None:
        member_scores = [scores[idx] for idx in members if idx < len(scores)]
        if member_scores:
            avg_score = sum(member_scores) / len(member_scores)

    # Build node data
    node_data = {
        "id": cluster.cluster_id,
        "level": cluster.level,
        "members": members,
        "member_count": member_count,
        "member_info": member_info,  # Full list for modal
        "member_info_tooltip": member_info_tooltip
        if item_names
        else [],  # Limited for tooltip
        "is_leaf": len(cluster.children) == 0,
    }

    # Only add avg_score if scores were provided and calculated successfully
    if avg_score is not None:
        node_data["avg_score"] = avg_score

    # Add children recursively
    if cluster.children:
        node_data["children"] = [
            _cluster_to_dict(child, all_clusters, item_names, cluster_members, scores)
            for child in cluster.children
        ]

    return node_data


def _calculate_tree_stats(
    clustering_result: Dict, scores: Optional[List[float]] = None
) -> Dict:
    """
    Calculate statistics about the clustering tree.

    Args:
        clustering_result: Output from hierarchical_clustering()
        scores: Optional list of scores for the original items

    Returns:
        Dictionary of statistics
    """
    merge_history = clustering_result["merge_history"]
    levels = clustering_result["levels"]
    cluster_members = clustering_result["cluster_members"]

    # Calculate average merge volume
    avg_volume_increase = (
        sum(vol for _, _, _, _, vol in merge_history) / len(merge_history)
        if merge_history
        else 0
    )

    # Calculate level distribution
    level_counts = {level: len(clusters) for level, clusters in levels.items()}

    # Calculate cluster size distribution
    cluster_sizes = [len(members) for members in cluster_members.values()]
    avg_cluster_size = sum(cluster_sizes) / len(cluster_sizes) if cluster_sizes else 0

    # Find largest merge
    largest_merge = max(merge_history, key=lambda x: x[4]) if merge_history else None

    stats = {
        "total_items": len(clustering_result["cluster_members"][0])
        if 0 in clustering_result["cluster_members"]
        else 0,
        "total_levels": max(levels.keys()) + 1 if levels else 0,
        "total_merges": len(merge_history),
        "avg_volume_increase": avg_volume_increase,
        "level_distribution": level_counts,
        "avg_cluster_size": avg_cluster_size,
        "largest_merge": {
            "level": largest_merge[0],
            "cluster1": largest_merge[1],
            "cluster2": largest_merge[2],
            "new_cluster": largest_merge[3],
            "volume_increase": largest_merge[4],
        }
        if largest_merge
        else None,
    }

    # Add score statistics if scores are provided
    if scores is not None and len(scores) > 0:
        stats["min_score"] = min(scores)
        stats["max_score"] = max(scores)
        stats["avg_score"] = sum(scores) / len(scores)
        stats["has_scores"] = True
    else:
        stats["has_scores"] = False

    return stats


def visualize_clustering_tree_enhanced(
    clustering_result: Dict,
    output_path: str = "enhanced_cluster_visualization.html",
    title: str = "Hierarchical Clustering Visualization",
    item_names: Optional[List[str]] = None,
    scores: Optional[List[float]] = None,
    width: int = 2400,
    height: int = 2000,
) -> str:
    """
    Create an enhanced interactive HTML visualization of the hierarchical clustering tree.

    Features:
    - Multiple view modes: Tree, Radial Tree, Dendrogram, Sunburst
    - Interactive zoom and pan
    - Search and filter functionality
    - Detailed tooltips
    - Cluster statistics
    - Export to PNG/SVG
    - Optional score visualization with color gradients

    Args:
        clustering_result: Output from hierarchical_clustering()
        output_path: Path to save the HTML file
        title: Title for the visualization
        item_names: Optional list of names for the original items (by index)
        scores: Optional list of scores for the original items (by index)
        width: Width of the visualization canvas
        height: Height of the visualization canvas

    Returns:
        Path to the generated HTML file
    """
    final_tree = clustering_result["final_tree"]
    all_clusters = clustering_result["all_clusters"]
    merge_history = clustering_result["merge_history"]
    cluster_members = clustering_result["cluster_members"]

    def safe_json_for_html(obj):
        """
        Convert object to JSON and escape it for safe embedding in HTML <script> tags.
        Handles: </script> tag injection, line separators, and other edge cases.
        """
        json_str = json.dumps(obj, indent=2, ensure_ascii=False)
        # Escape closing script tags
        json_str = json_str.replace("</", "<\\/")
        # Escape Unicode line/paragraph separators that can break JavaScript
        json_str = json_str.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
        return json_str

    # Convert tree to D3-friendly format
    tree_data = _cluster_to_dict(
        final_tree, all_clusters, item_names, cluster_members, scores
    )
    tree_json = safe_json_for_html(tree_data)

    # Calculate statistics
    stats = _calculate_tree_stats(clustering_result, scores)
    stats_json = safe_json_for_html(stats)

    # Prepare merge history for table
    merge_history_data = []
    for idx, (level, c1_id, c2_id, new_id, vol_increase) in enumerate(merge_history):
        c1_members = len(cluster_members[c1_id])
        c2_members = len(cluster_members[c2_id])
        merge_history_data.append(
            {
                "step": idx + 1,
                "level": level,
                "cluster1_id": c1_id,
                "cluster1_size": c1_members,
                "cluster2_id": c2_id,
                "cluster2_size": c2_members,
                "new_cluster_id": new_id,
                "volume_increase": vol_increase,
            }
        )
    merge_history_json = safe_json_for_html(merge_history_data)

    # Build score stat cards HTML if scores are available
    score_cards_html = ""
    if stats.get("has_scores", False):
        score_cards_html = f"""
                <div class="stat-card">
                    <span class="number">{stats["avg_score"]:.2f}</span>
                    <span class="label">Avg Score</span>
                </div>
                <div class="stat-card">
                    <span class="number">{stats["min_score"]:.2f} - {stats["max_score"]:.2f}</span>
                    <span class="label">Score Range</span>
                </div>"""

    # Create HTML content
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <script src="https://d3js.org/d3.v7.min.js"></script>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}

        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, Cantarell, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }}

        .container {{
            max-width: 2000px;
            margin: 0 auto;
            background: white;
            border-radius: 12px;
            box-shadow: 0 20px 60px rgba(0,0,0,0.3);
            overflow: hidden;
        }}

        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px 40px;
        }}

        .header h1 {{
            font-size: 36px;
            margin-bottom: 10px;
            font-weight: 700;
        }}

        .header p {{
            opacity: 0.9;
            font-size: 16px;
        }}

        .stats-panel {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-top: 25px;
        }}

        .stat-card {{
            background: rgba(255,255,255,0.15);
            backdrop-filter: blur(10px);
            padding: 20px;
            border-radius: 10px;
            border: 1px solid rgba(255,255,255,0.2);
            transition: all 0.3s ease;
        }}

        .stat-card:hover {{
            background: rgba(255,255,255,0.25);
            transform: translateY(-2px);
        }}

        .stat-card .number {{
            font-size: 32px;
            font-weight: bold;
            display: block;
            margin-bottom: 5px;
        }}

        .stat-card .label {{
            font-size: 13px;
            opacity: 0.9;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}

        .controls {{
            background: #f8f9fa;
            padding: 20px 40px;
            border-bottom: 1px solid #e0e0e0;
            display: flex;
            flex-wrap: wrap;
            gap: 15px;
            align-items: center;
        }}

        .control-group {{
            display: flex;
            align-items: center;
            gap: 10px;
        }}

        .control-group label {{
            font-weight: 600;
            color: #555;
            font-size: 14px;
        }}

        .btn {{
            background: #667eea;
            color: white;
            border: none;
            padding: 10px 20px;
            border-radius: 6px;
            cursor: pointer;
            font-size: 14px;
            font-weight: 600;
            transition: all 0.3s ease;
            display: inline-flex;
            align-items: center;
            gap: 8px;
        }}

        .btn:hover {{
            background: #5568d3;
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
        }}

        .btn:active {{
            transform: translateY(0);
        }}

        .btn-secondary {{
            background: #6c757d;
        }}

        .btn-secondary:hover {{
            background: #5a6268;
        }}

        .btn-success {{
            background: #28a745;
        }}

        .btn-success:hover {{
            background: #218838;
        }}

        select, input[type="text"], input[type="number"] {{
            padding: 8px 12px;
            border: 2px solid #e0e0e0;
            border-radius: 6px;
            font-size: 14px;
            transition: border-color 0.3s ease;
        }}

        select:focus, input:focus {{
            outline: none;
            border-color: #667eea;
        }}

        .visualization-container {{
            padding: 40px;
            background: #fafafa;
            overflow: auto;
            max-height: calc(100vh - 400px);
        }}

        #viz-canvas {{
            background: white;
            border-radius: 8px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            overflow: visible;
            display: inline-block;
        }}

        .node circle {{
            fill: #fff;
            stroke: #667eea;
            stroke-width: 2px;
            cursor: pointer;
            transition: all 0.3s ease;
        }}

        .node circle:hover {{
            stroke-width: 3px;
            stroke: #5568d3;
            filter: drop-shadow(0 0 8px rgba(102, 126, 234, 0.6));
        }}

        .node.leaf circle {{
            fill: #e8f4f8;
        }}

        .node text {{
            font-size: 11px;
            font-weight: 600;
            fill: #333;
            pointer-events: none;
        }}

        .link {{
            fill: none;
            stroke: #ccc;
            stroke-width: 1.5px;
            transition: all 0.3s ease;
        }}

        .link:hover {{
            stroke: #667eea;
            stroke-width: 2.5px;
        }}

        .tooltip {{
            position: absolute;
            background: rgba(0, 0, 0, 0.9);
            color: white;
            padding: 12px 16px;
            border-radius: 8px;
            font-size: 13px;
            pointer-events: none;
            z-index: 1000;
            max-width: 350px;
            box-shadow: 0 4px 12px rgba(0,0,0,0.3);
            line-height: 1.6;
        }}

        .tooltip h4 {{
            margin: 0 0 8px 0;
            font-size: 15px;
            color: #667eea;
            border-bottom: 1px solid rgba(255,255,255,0.3);
            padding-bottom: 6px;
        }}

        .tooltip .member-list {{
            max-height: 150px;
            overflow-y: auto;
            margin-top: 8px;
            padding-top: 8px;
            border-top: 1px solid rgba(255,255,255,0.2);
        }}

        .tooltip .member-item {{
            padding: 3px 0;
            font-size: 12px;
            color: #ddd;
        }}

        .sidebar {{
            position: fixed;
            right: -400px;
            top: 0;
            width: 400px;
            height: 100vh;
            background: white;
            box-shadow: -2px 0 10px rgba(0,0,0,0.2);
            transition: right 0.3s ease;
            z-index: 1001;
            overflow-y: auto;
        }}

        .sidebar.open {{
            right: 0;
        }}

        .sidebar-header {{
            background: #667eea;
            color: white;
            padding: 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}

        .sidebar-header h3 {{
            margin: 0;
            font-size: 20px;
        }}

        .sidebar-content {{
            padding: 20px;
        }}

        .close-sidebar {{
            background: rgba(255,255,255,0.2);
            border: none;
            color: white;
            width: 30px;
            height: 30px;
            border-radius: 50%;
            cursor: pointer;
            font-size: 18px;
            transition: all 0.3s ease;
        }}

        .close-sidebar:hover {{
            background: rgba(255,255,255,0.3);
        }}

        .merge-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
            margin-top: 15px;
        }}

        .merge-table th {{
            background: #f8f9fa;
            color: #333;
            padding: 10px;
            text-align: left;
            font-weight: 600;
            border-bottom: 2px solid #e0e0e0;
            position: sticky;
            top: 0;
        }}

        .merge-table td {{
            padding: 8px 10px;
            border-bottom: 1px solid #f0f0f0;
        }}

        .merge-table tr:hover {{
            background: #f8f9ff;
        }}

        .search-highlight {{
            fill: #ffc107 !important;
            stroke: #ff9800 !important;
            stroke-width: 3px !important;
        }}

        .level-0 {{ fill: #e3f2fd; }}
        .level-1 {{ fill: #bbdefb; }}
        .level-2 {{ fill: #90caf9; }}
        .level-3 {{ fill: #64b5f6; }}
        .level-4 {{ fill: #42a5f5; }}
        .level-5 {{ fill: #2196f3; }}
        .level-6 {{ fill: #1e88e5; }}
        .level-7 {{ fill: #1976d2; }}
        .level-8 {{ fill: #1565c0; }}

        .fade {{
            opacity: 0.2;
        }}

        @keyframes pulse {{
            0%, 100% {{ transform: scale(1); }}
            50% {{ transform: scale(1.1); }}
        }}

        .highlight-node circle {{
            animation: pulse 1s ease-in-out infinite;
            fill: #ffc107 !important;
            stroke: #ff9800 !important;
        }}

        /* Modal styles */
        .modal {{
            display: none;
            position: fixed;
            z-index: 2000;
            left: 0;
            top: 0;
            width: 100%;
            height: 100%;
            background-color: rgba(0, 0, 0, 0.7);
            backdrop-filter: blur(4px);
            align-items: center;
            justify-content: center;
        }}

        .modal-content {{
            background: white;
            border-radius: 12px;
            width: 90%;
            max-width: 900px;
            max-height: 85vh;
            display: flex;
            flex-direction: column;
            box-shadow: 0 10px 40px rgba(0, 0, 0, 0.3);
            animation: modalSlideIn 0.3s ease-out;
        }}

        @keyframes modalSlideIn {{
            from {{
                opacity: 0;
                transform: translateY(-50px);
            }}
            to {{
                opacity: 1;
                transform: translateY(0);
            }}
        }}

        .modal-header {{
            padding: 25px 30px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-radius: 12px 12px 0 0;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}

        .modal-header h2 {{
            margin: 0;
            font-size: 22px;
            font-weight: 600;
        }}

        .modal-close {{
            background: rgba(255, 255, 255, 0.2);
            border: none;
            color: white;
            width: 35px;
            height: 35px;
            border-radius: 50%;
            font-size: 28px;
            cursor: pointer;
            transition: all 0.3s ease;
            display: flex;
            align-items: center;
            justify-content: center;
            line-height: 1;
        }}

        .modal-close:hover {{
            background: rgba(255, 255, 255, 0.3);
            transform: rotate(90deg);
        }}

        .modal-body {{
            padding: 30px;
            overflow-y: auto;
            max-height: calc(85vh - 100px);
        }}

        .prompt-list {{
            display: flex;
            flex-direction: column;
            gap: 15px;
        }}

        .prompt-item {{
            background: #f8f9fa;
            border-radius: 8px;
            padding: 15px;
            border-left: 4px solid #667eea;
            transition: all 0.3s ease;
        }}

        .prompt-item:hover {{
            background: #e9ecef;
            border-left-color: #5568d3;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
        }}

        .prompt-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 10px;
        }}

        .prompt-id {{
            font-weight: 700;
            color: #667eea;
            font-size: 14px;
            background: white;
            padding: 4px 10px;
            border-radius: 4px;
        }}

        .prompt-text {{
            color: #333;
            line-height: 1.6;
            font-size: 14px;
            white-space: pre-wrap;
            word-wrap: break-word;
        }}

        /* Scrollbar styling for modal and visualization */
        .modal-body::-webkit-scrollbar,
        .visualization-container::-webkit-scrollbar {{
            width: 10px;
            height: 10px;
        }}

        .modal-body::-webkit-scrollbar-track,
        .visualization-container::-webkit-scrollbar-track {{
            background: #f1f1f1;
            border-radius: 10px;
        }}

        .modal-body::-webkit-scrollbar-thumb,
        .visualization-container::-webkit-scrollbar-thumb {{
            background: #667eea;
            border-radius: 10px;
        }}

        .modal-body::-webkit-scrollbar-thumb:hover,
        .visualization-container::-webkit-scrollbar-thumb:hover {{
            background: #5568d3;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>{title}</h1>
            <p>Interactive hierarchical clustering visualization with multiple view modes</p>

            <div class="stats-panel">
                <div class="stat-card">
                    <span class="number">{stats["total_items"]}</span>
                    <span class="label">Total Items</span>
                </div>
                <div class="stat-card">
                    <span class="number">{stats["total_levels"]}</span>
                    <span class="label">Levels</span>
                </div>
                <div class="stat-card">
                    <span class="number">{stats["total_merges"]}</span>
                    <span class="label">Merges</span>
                </div>
                <div class="stat-card">
                    <span class="number">{stats["avg_volume_increase"]:.3f}</span>
                    <span class="label">Avg Volume Δ</span>
                </div>{score_cards_html}
            </div>
        </div>

        <div class="controls">
            <div class="control-group">
                <label for="view-mode">View Mode:</label>
                <select id="view-mode">
                    <option value="tree">Horizontal Tree</option>
                    <option value="vertical-tree">Vertical Tree</option>
                    <option value="radial">Radial Tree</option>
                    <option value="cluster">Cluster Dendrogram</option>
                </select>
            </div>

            <div class="control-group">
                <label for="search">Search Cluster:</label>
                <input type="text" id="search" placeholder="Cluster ID or member ID">
            </div>

            <div class="control-group">
                <label for="level-filter">Filter Level:</label>
                <select id="level-filter">
                    <option value="all">All Levels</option>
                </select>
            </div>

            <div class="control-group">
                <button class="btn" onclick="resetZoom()">
                    <span>↺</span> Reset Zoom
                </button>
                <button class="btn btn-secondary" onclick="expandAll()">
                    Expand All
                </button>
                <button class="btn btn-secondary" onclick="collapseAll()">
                    Collapse All
                </button>
                <button class="btn btn-success" onclick="toggleSidebar()">
                    📊 Merge History
                </button>
            </div>
        </div>

        <div class="visualization-container">
            <div id="viz-canvas"></div>
        </div>
    </div>

    <div id="sidebar" class="sidebar">
        <div class="sidebar-header">
            <h3>Merge History</h3>
            <button class="close-sidebar" onclick="toggleSidebar()">×</button>
        </div>
        <div class="sidebar-content">
            <table class="merge-table">
                <thead>
                    <tr>
                        <th>Step</th>
                        <th>Level</th>
                        <th>C1 (size)</th>
                        <th>C2 (size)</th>
                        <th>New</th>
                        <th>ΔVol</th>
                    </tr>
                </thead>
                <tbody id="merge-table-body">
                </tbody>
            </table>
        </div>
    </div>

    <div id="tooltip" class="tooltip" style="display: none;"></div>

    <!-- Modal for full prompts -->
    <div id="prompt-modal" class="modal">
        <div class="modal-content">
            <div class="modal-header">
                <h2 id="modal-title">Cluster Details</h2>
                <button class="modal-close" onclick="closeModal()">&times;</button>
            </div>
            <div id="modal-content" class="modal-body">
                <!-- Content will be populated by JavaScript -->
            </div>
        </div>
    </div>

    <script>
        // Data
        const treeData = {tree_json};
        const stats = {stats_json};
        const mergeHistory = {merge_history_json};

        // HTML escape function to prevent XSS and HTML injection
        function escapeHtml(text) {{
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }}

        // Configuration
        const width = {width};
        const height = {height};
        let currentViewMode = 'tree';

        // D3 Setup
        const svg = d3.select("#viz-canvas")
            .append("svg")
            .attr("width", width)
            .attr("height", height);

        const g = svg.append("g");

        // Zoom behavior
        const zoom = d3.zoom()
            .scaleExtent([0.05, 5])
            .on("zoom", (event) => {{
                g.attr("transform", event.transform);
            }});

        svg.call(zoom);

        // Tooltip
        const tooltip = d3.select("#tooltip");

        // Color scale - use score-based if scores available, otherwise level-based
        let colorScale;
        if (stats.has_scores) {{
            colorScale = d3.scaleSequential(d3.interpolateRdYlGn)
                .domain([stats.min_score, stats.max_score]);
        }} else {{
            colorScale = d3.scaleSequential(d3.interpolateBlues)
                .domain([0, stats.total_levels]);
        }}

        // Initialize
        populateLevelFilter();
        populateMergeHistory();
        renderVisualization();

        // Event listeners
        d3.select("#view-mode").on("change", function() {{
            currentViewMode = this.value;
            renderVisualization();
        }});

        d3.select("#search").on("input", function() {{
            searchCluster(this.value);
        }});

        d3.select("#level-filter").on("change", function() {{
            filterByLevel(this.value);
        }});

        function renderVisualization() {{
            g.selectAll("*").remove();

            switch(currentViewMode) {{
                case 'tree':
                    renderHorizontalTree();
                    break;
                case 'vertical-tree':
                    renderVerticalTree();
                    break;
                case 'radial':
                    renderRadialTree();
                    break;
                case 'cluster':
                    renderClusterDendrogram();
                    break;
            }}
        }}

        function renderHorizontalTree() {{
            const treeLayout = d3.tree()
                .size([height * 2, width - 300])
                .separation((a, b) => (a.parent === b.parent ? 2 : 3));

            const root = d3.hierarchy(treeData);
            const treeNodes = treeLayout(root);

            g.attr("transform", "translate(50, 50)");

            // Links
            g.selectAll(".link")
                .data(treeNodes.links())
                .enter()
                .append("path")
                .attr("class", "link")
                .attr("d", d3.linkHorizontal()
                    .x(d => d.y)
                    .y(d => d.x));

            // Nodes
            const node = g.selectAll(".node")
                .data(treeNodes.descendants())
                .enter()
                .append("g")
                .attr("class", d => `node ${{d.data.is_leaf ? 'leaf' : ''}} level-${{d.data.level}}`)
                .attr("transform", d => `translate(${{d.y}},${{d.x}})`)
                .attr("data-cluster-id", d => d.data.id)
                .attr("data-level", d => d.data.level)
                .on("mouseover", showTooltip)
                .on("mouseout", hideTooltip)
                .on("click", showModal);

            node.append("circle")
                .attr("r", d => d.data.is_leaf ? 6 : 8)
                .style("fill", d => {{
                    if (stats.has_scores && d.data.avg_score !== undefined) {{
                        return colorScale(d.data.avg_score);
                    }} else {{
                        return colorScale(d.data.level);
                    }}
                }});

            const textNode = node.append("text")
                .attr("dy", ".35em")
                .attr("x", d => d.children || d._children ? -12 : 12)
                .style("text-anchor", d => d.children || d._children ? "end" : "start");

            textNode.append("tspan")
                .text(d => `C${{d.data.id}} (${{d.data.member_count}})`);

            textNode.append("tspan")
                .attr("dx", "3")
                .style("font-size", "9px")
                .style("fill", "#666")
                .style("font-weight", "normal")
                .text(d => {{
                    if (stats.has_scores && d.data.avg_score !== undefined) {{
                        return `[${{d.data.avg_score.toFixed(1)}}]`;
                    }}
                    return "";
                }});
        }}

        function renderVerticalTree() {{
            const treeLayout = d3.tree()
                .size([width * 2, height - 200])
                .separation((a, b) => (a.parent === b.parent ? 2 : 3));

            const root = d3.hierarchy(treeData);
            const treeNodes = treeLayout(root);

            g.attr("transform", "translate(50, 50)");

            // Links
            g.selectAll(".link")
                .data(treeNodes.links())
                .enter()
                .append("path")
                .attr("class", "link")
                .attr("d", d3.linkVertical()
                    .x(d => d.x)
                    .y(d => d.y));

            // Nodes
            const node = g.selectAll(".node")
                .data(treeNodes.descendants())
                .enter()
                .append("g")
                .attr("class", d => `node ${{d.data.is_leaf ? 'leaf' : ''}} level-${{d.data.level}}`)
                .attr("transform", d => `translate(${{d.x}},${{d.y}})`)
                .attr("data-cluster-id", d => d.data.id)
                .attr("data-level", d => d.data.level)
                .on("mouseover", showTooltip)
                .on("mouseout", hideTooltip)
                .on("click", showModal);

            node.append("circle")
                .attr("r", d => d.data.is_leaf ? 6 : 8)
                .style("fill", d => {{
                    if (stats.has_scores && d.data.avg_score !== undefined) {{
                        return colorScale(d.data.avg_score);
                    }} else {{
                        return colorScale(d.data.level);
                    }}
                }});

            const textNode = node.append("text")
                .attr("dy", -15)
                .style("text-anchor", "middle");

            textNode.append("tspan")
                .text(d => `C${{d.data.id}}`);

            textNode.append("tspan")
                .attr("dx", "3")
                .style("font-size", "9px")
                .style("fill", "#666")
                .style("font-weight", "normal")
                .text(d => {{
                    if (stats.has_scores && d.data.avg_score !== undefined) {{
                        return `[${{d.data.avg_score.toFixed(1)}}]`;
                    }}
                    return "";
                }});
        }}

        function renderRadialTree() {{
            const radius = Math.min(width, height) - 100;

            const treeLayout = d3.tree()
                .size([2 * Math.PI, radius])
                .separation((a, b) => (a.parent === b.parent ? 3 : 5) / a.depth);

            const root = d3.hierarchy(treeData);
            const treeNodes = treeLayout(root);

            g.attr("transform", `translate(${{width/2}},${{height/2}})`);

            // Links
            g.selectAll(".link")
                .data(treeNodes.links())
                .enter()
                .append("path")
                .attr("class", "link")
                .attr("d", d3.linkRadial()
                    .angle(d => d.x)
                    .radius(d => d.y));

            // Nodes
            const node = g.selectAll(".node")
                .data(treeNodes.descendants())
                .enter()
                .append("g")
                .attr("class", d => `node ${{d.data.is_leaf ? 'leaf' : ''}} level-${{d.data.level}}`)
                .attr("transform", d => `rotate(${{d.x * 180 / Math.PI - 90}}) translate(${{d.y}},0)`)
                .attr("data-cluster-id", d => d.data.id)
                .attr("data-level", d => d.data.level)
                .on("mouseover", showTooltip)
                .on("mouseout", hideTooltip)
                .on("click", showModal);

            node.append("circle")
                .attr("r", d => d.data.is_leaf ? 5 : 7)
                .style("fill", d => {{
                    if (stats.has_scores && d.data.avg_score !== undefined) {{
                        return colorScale(d.data.avg_score);
                    }} else {{
                        return colorScale(d.data.level);
                    }}
                }});

            const textNode = node.append("text")
                .attr("dy", ".31em")
                .attr("x", d => d.x < Math.PI === !d.children ? 6 : -6)
                .style("text-anchor", d => d.x < Math.PI === !d.children ? "start" : "end")
                .attr("transform", d => d.x >= Math.PI ? "rotate(180)" : null);

            textNode.append("tspan")
                .text(d => `C${{d.data.id}}`);

            textNode.append("tspan")
                .attr("dx", "3")
                .style("font-size", "9px")
                .style("fill", "#666")
                .style("font-weight", "normal")
                .text(d => {{
                    if (stats.has_scores && d.data.avg_score !== undefined) {{
                        return `[${{d.data.avg_score.toFixed(1)}}]`;
                    }}
                    return "";
                }});
        }}

        function renderClusterDendrogram() {{
            const cluster = d3.cluster()
                .size([height * 2, width - 300])
                .separation((a, b) => (a.parent === b.parent ? 2 : 3));

            const root = d3.hierarchy(treeData);
            const clusterNodes = cluster(root);

            g.attr("transform", "translate(50, 50)");

            // Links
            g.selectAll(".link")
                .data(clusterNodes.links())
                .enter()
                .append("path")
                .attr("class", "link")
                .attr("d", d => `
                    M${{d.source.y}},${{d.source.x}}
                    V${{d.target.x}}
                    H${{d.target.y}}
                `);

            // Nodes
            const node = g.selectAll(".node")
                .data(clusterNodes.descendants())
                .enter()
                .append("g")
                .attr("class", d => `node ${{d.data.is_leaf ? 'leaf' : ''}} level-${{d.data.level}}`)
                .attr("transform", d => `translate(${{d.y}},${{d.x}})`)
                .attr("data-cluster-id", d => d.data.id)
                .attr("data-level", d => d.data.level)
                .on("mouseover", showTooltip)
                .on("mouseout", hideTooltip)
                .on("click", showModal);

            node.append("circle")
                .attr("r", d => d.data.is_leaf ? 6 : 8)
                .style("fill", d => {{
                    if (stats.has_scores && d.data.avg_score !== undefined) {{
                        return colorScale(d.data.avg_score);
                    }} else {{
                        return colorScale(d.data.level);
                    }}
                }});

            const textNode = node.append("text")
                .attr("dy", ".35em")
                .attr("x", d => d.children ? -12 : 12)
                .style("text-anchor", d => d.children ? "end" : "start");

            textNode.append("tspan")
                .text(d => `C${{d.data.id}} (${{d.data.member_count}})`);

            textNode.append("tspan")
                .attr("dx", "3")
                .style("font-size", "9px")
                .style("fill", "#666")
                .style("font-weight", "normal")
                .text(d => {{
                    if (stats.has_scores && d.data.avg_score !== undefined) {{
                        return `[${{d.data.avg_score.toFixed(1)}}]`;
                    }}
                    return "";
                }});
        }}

        function showTooltip(event, d) {{
            const data = d.data;
            let html = `<h4>Cluster ${{data.id}}</h4>`;
            html += `<div><strong>Level:</strong> ${{data.level}}</div>`;
            html += `<div><strong>Members:</strong> ${{data.member_count}}</div>`;
            html += `<div><strong>Type:</strong> ${{data.is_leaf ? 'Leaf' : 'Internal'}}</div>`;
            if (stats.has_scores && data.avg_score !== undefined) {{
                html += `<div><strong>Avg Score:</strong> ${{data.avg_score.toFixed(2)}}</div>`;
            }}
            html += `<div style="margin-top: 8px; padding-top: 8px; border-top: 1px solid rgba(255,255,255,0.3); font-size: 11px; color: #aaa;">💡 Click to view all prompts</div>`;

            // Use limited tooltip version
            if (data.member_info_tooltip && data.member_info_tooltip.length > 0) {{
                html += `<div class="member-list"><strong>Items (preview):</strong>`;
                data.member_info_tooltip.forEach(item => {{
                    const truncated = item.name.length > 50 ? item.name.substring(0, 50) + '...' : item.name;
                    html += `<div class="member-item">#${{item.id}}: ${{escapeHtml(truncated)}}</div>`;
                }});
                if (data.member_count > data.member_info_tooltip.length) {{
                    html += `<div class="member-item">... and ${{data.member_count - data.member_info_tooltip.length}} more</div>`;
                }}
                html += `</div>`;
            }}

            tooltip.html(html)
                .style("display", "block")
                .style("left", (event.pageX + 10) + "px")
                .style("top", (event.pageY - 10) + "px");
        }}

        function hideTooltip() {{
            tooltip.style("display", "none");
        }}

        function showModal(event, d) {{
            const data = d.data;
            const modal = document.getElementById('prompt-modal');
            const modalTitle = document.getElementById('modal-title');
            const modalContent = document.getElementById('modal-content');

            // Set title
            modalTitle.textContent = `Cluster ${{data.id}} - ${{data.member_count}} item${{data.member_count !== 1 ? 's' : ''}} (Level ${{data.level}})`;

            // Build content
            let html = '';
            if (data.member_info && data.member_info.length > 0) {{
                html += '<div class="prompt-list">';
                data.member_info.forEach(item => {{
                    html += `
                        <div class="prompt-item">
                            <div class="prompt-header">
                                <span class="prompt-id">#${{item.id}}</span>
                            </div>
                            <div class="prompt-text">${{escapeHtml(item.name)}}</div>
                        </div>
                    `;
                }});
                html += '</div>';
            }} else {{
                html = '<div style="padding: 20px; text-align: center; color: #999;">No item names available</div>';
            }}

            modalContent.innerHTML = html;
            modal.style.display = 'flex';
        }}

        function closeModal() {{
            document.getElementById('prompt-modal').style.display = 'none';
        }}

        // Close modal when clicking outside
        window.onclick = function(event) {{
            const modal = document.getElementById('prompt-modal');
            if (event.target === modal) {{
                closeModal();
            }}
        }}

        // Close modal with Escape key
        document.addEventListener('keydown', function(event) {{
            if (event.key === 'Escape') {{
                closeModal();
            }}
        }});

        function expandAll() {{
            function expand(d) {{
                if (d._children) {{
                    d.children = d._children;
                    d._children = null;
                }}
                if (d.children) {{
                    d.children.forEach(expand);
                }}
            }}
            expand(d3.hierarchy(treeData));
            renderVisualization();
        }}

        function collapseAll() {{
            function collapse(d) {{
                if (d.children) {{
                    d._children = d.children;
                    d.children = null;
                }}
                if (d._children) {{
                    d._children.forEach(collapse);
                }}
            }}
            collapse(d3.hierarchy(treeData));
            renderVisualization();
        }}

        function resetZoom() {{
            svg.transition()
                .duration(750)
                .call(zoom.transform, d3.zoomIdentity);
        }}

        function searchCluster(query) {{
            g.selectAll(".node").classed("highlight-node", false);
            g.selectAll(".node").classed("fade", false);

            if (!query) return;

            const searchId = parseInt(query);
            if (isNaN(searchId)) return;

            g.selectAll(".node").classed("fade", true);

            const matchingNode = g.selectAll(".node")
                .filter(function() {{
                    const clusterId = parseInt(d3.select(this).attr("data-cluster-id"));
                    const members = d3.select(this).datum().data.members || [];
                    return clusterId === searchId || members.includes(searchId);
                }});

            matchingNode.classed("fade", false)
                       .classed("highlight-node", true);
        }}

        function filterByLevel(level) {{
            if (level === 'all') {{
                g.selectAll(".node").style("opacity", 1);
                g.selectAll(".link").style("opacity", 1);
            }} else {{
                const targetLevel = parseInt(level);
                g.selectAll(".node").style("opacity", function() {{
                    const nodeLevel = parseInt(d3.select(this).attr("data-level"));
                    return nodeLevel === targetLevel ? 1 : 0.2;
                }});
            }}
        }}

        function populateLevelFilter() {{
            const select = d3.select("#level-filter");
            for (let i = 0; i < stats.total_levels; i++) {{
                select.append("option")
                    .attr("value", i)
                    .text(`Level ${{i}}`);
            }}
        }}

        function populateMergeHistory() {{
            const tbody = d3.select("#merge-table-body");
            mergeHistory.forEach(merge => {{
                const row = tbody.append("tr");
                row.append("td").text(merge.step);
                row.append("td").text(merge.level);
                row.append("td").text(`C${{merge.cluster1_id}} (${{merge.cluster1_size}})`);
                row.append("td").text(`C${{merge.cluster2_id}} (${{merge.cluster2_size}})`);
                row.append("td").text(`C${{merge.new_cluster_id}}`);
                row.append("td").text(merge.volume_increase.toFixed(4));
            }});
        }}

        function toggleSidebar() {{
            const sidebar = document.getElementById("sidebar");
            sidebar.classList.toggle("open");
        }}
    </script>
</body>
</html>
"""

    # Write to file
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"Enhanced visualization saved to: {output_path}")
    return output_path
